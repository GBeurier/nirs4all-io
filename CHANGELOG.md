# Changelog

## [0.8.0] - Unreleased

- Reopened datasets use the declared sample, group and unit columns for new rows even when other columns have identical values.
- IO names the conflicting files when a dataset has more than one folds file or vendor reference table.
- IO refuses missing files and unrecognized names in an explicit file list. A folder scan still skips unrelated files.

- Dataset requests can read named bytes on a page. IO reads JCAMP-DX spectra through Formats and opens saved tables for row queries and edits.
- `feature_names` and the header of a file in a configuration give their unit when every name writes it, as in `5000 cm-1`.
- `repetition: false` warns when several rows have the same `sample_id`: they stay in one part of each fold.
- Images, series and a mixed table in one dataset can lack samples. The empty cells of the table and the hidden measurements of an
  absent series were refused.
- Band titles such as `5000 cm-1` give their unit, and a declared `unit` applies to DataFrame columns too. Whole numbers in equal steps from a small start, such as `1, 5, 9`, stay names. When the training is in cm-1, rows in nm with the same numbers are read in cm-1, with a warning.
- The numeric titles of every DataFrame in a configuration are wavelengths in nm, with several sources and with other settings beside them too. A source can be a list of rows. Whole targets given as floats stay floats in a package.
- Python reads tuples and configured arrays with the same IO tables. Float32 targets retain their precision. Packages respect metadata columns and missing-value settings, and memory limits count all tables. For a configuration with arrays, `load` returns the assembled summary like a file. Use `to_dataset_package(...).to_assembled()` for the arrays.
- Python now exports package types directly from `nirs4all_io`. Read representation IDs from `package.manifest().entries`. Use `to_spec` for configuration keys, `load_rows` and `dataset_item` for sample names, metadata and source columns, and `Dataset.take(...).to_dict()` for parent rows.
- Use `Dataset.to_matrix_regression` or `Dataset.to_masked_matrix_regression` in place of projection shortcuts. Read a source's `presence_mask` directly and select samples with `take`. Multimodal records own their arrays. Use the cohort's `descriptors()` and `schema_descriptors()`.

- Signal detection accepts a confidence threshold for a matrix and keeps the default of 0.7 for datasets.
- IO warns when it reads several targets by position because only one table has names. Dataset configurations can take tables in memory through the same reader as Python.
- Stacked files take column names from the first file with a header. IO warns which files it reads by position. Joining columns beside named ones gives each unnamed column a name such as `column_1`.
- RESULT-CHANGES IO matches bands and targets by name, including explicit digits. Default pandas and R columns match training labels such as `1, 0`, `y1, y0` or `V2, V1` by number. If training columns had no names, these labels on new rows also match by number. Bare arrays and headerless files keep their positions.
- A variation file takes the bands of its parent when they are the same numbers written in another way: `1100.0` or `X1100` for `1100`.
- A sample selector can read a copy by its own name, including its spectrum and the target and metadata of its original.
- Python keeps missing group and sample labels, targets and metadata from masked arrays and pandas. A configuration refuses misplaced array settings such as `wavelengths`.
- Dataset records keep measured numbers beside class labels and store booleans as 0 or 1. Numeric table headings give wavelengths in nm. Creation and append check names and exact sample IDs.
- IO reads YAML configurations and fold files for Python too. Dataset names keep leading zeros, repeated YAML keys are refused and `skiprows: 01` skips one row.

- Dataset selectors and folds use the sample names in metadata. Added targets and test rows follow column names, including their missing values. Reading targets refuses extra rows.
- Python providers keep specimen IDs, repetition IDs and metadata in row order. Python checks copies against their original targets and can fingerprint packed series. A left join keeps missing measurements distinct from absent rows in JSON.

- A dataset record can select measured rows by partition, sample name and metadata with the same conditions as a view.

- Predictions check that the names supplied by a caller and an estimator agree in row order.
- Score and calibration rows accept numeric text for measured targets. Dataset views return the original row names of a selection without its copies.

- Python keeps the declared sample ids when filling each partition of a `SpectroDataset`.
- Added rows and copies follow the original sources and bands. Metadata edits preserve cell types and update inferred sample names and repetition counts. Unequal target columns are refused.
- `DatasetView` selects positions, edits rows and reports the settings that apply to a dataset while the host keeps the spectra.

- Selecting rows keeps their original positions and row numbers aligned with the spectra, including across sources.
- Repeated `sample_id` values in metadata keep scans of the same specimen together in folds, scores and calibration. Explicit `sample_ids` take precedence.
- Text targets such as `"01"` stay text in arrays and NumPy files. In Python a rectangular list of numeric rows is a single matrix.

- Dataset files must use `repetitions` to join scans. Settings from nirs4all 1.10 are refused.
- Targets keep `float32` from Python mappings and `.npy` files. Only datasets with `float32` targets in every labelled
  partition use that type, so a `float32` training file no longer rounds the `float64` test targets of a Parquet file.
- **`s0`, `s1` that you declare stay the names of your samples.** They were read as row numbers, so new rows that hold
  training samples under these names became other samples. A record says in `numbered_rows` that nobody named its rows, or
  which names nobody gave when only some rows have one. `Dataset` of Python and of JavaScript keep this mark.
- **A record with some rows of a dataset says which ones in `parent`**: the identity of this dataset, by its spectra and its
  targets, and the place of each row there. `row_parent` and `parent_of_rows` give it, and `Dataset.take` writes it for rows
  without names. Two rows are the same when dataset and place are, or when you gave them one name.
- The names of the rows are in the column `io.sample_id` of the package of a dataset, never in `sample_id`, which is a name for a
  column of the user.
- **`append_rows` never changes a declared name.** When it is also the number of a row that nobody named, this row gets another
  one, `dataset:s0`, and the answer has the new numbers.
- **Each entry of `sources` and `variations` needs the same number of files in every partition that the list has.** An entry
  with `train_x` alone and another one with `test_x` alone were paired by position, so a model was tested on another
  sensor. The error names the entry.
- **The first row of a sheet with a declared `decimal_separator` stays a sample**, as for a text file: `1,5` was read as a
  name, so the sheet lost its first row.
- Python: the columns of `metadata` follow the order of the rows. A pandas column with another index was joined by its
  labels, which moved or removed the values.
- Two entries of `sources` or `variations` with the same name are refused. The files of the second one took the place of
  the first, or a later message named an internal key.
- `files` beside `train_x` or another key of the same partition is refused in an entry of `sources` or `variations`. One
  of them was ignored.
- The names of the entries of `sources` stay the names of the sources also when each entry has one file.
- A configuration with a list of `sources` or `variations` and without a name takes the one of its first entry, as in
  nirs4all 1.10: `multisource_nir`, `variations_raw`.
- Python: complex numbers in the targets are refused. Each of them became a class.
- A wavelength or another coordinate that two columns share is named in the error. It said "Coordinate values/length
  mismatch".
- The record of a dataset with a reference partition names the sample of each of its rows, from `repetition` or from the
  declared `sample_id`, also for single scans. Core then refuses a reference that holds specimens of the training or test
  rows.
- A workbook with several sheets gives a warning with the sheet that is read, the first one, and how to choose another
  with `sheet_name`. A declared `sheet_name` gives none.
- Two files that are paired by position, and whose columns of sample names differ in some rows, give a warning with the
  number of these rows, also when the columns have two titles, as `sample_id` and `code`. With one title and the same
  names in other rows they stay refused.
- `decimal_separator` also acts on the texts of a sheet: a column of `1,25` is read as numbers. It stayed text, so a
  target was a class. A column without this mark, or with a word, stays as it is. The Python oracle has the same rule.
- `header: 1` and higher is the row with the names, as in pandas, for text files and sheets. The rows above it are left out.
  `has_header` and `header` that say opposite things are refused: one of them won without a message.
- The columns of a matrix without names have no wavelengths: its `header_unit` in `nm` or `cm-1` has no effect, with a
  warning. The places 0, 1, 2 were read as wavelengths.
- Messages: a text such as `5,125` among the spectra names `decimal_separator`. A row with one field more than the names
  says to give the first column a title or to remove the last separator. A second column `0.85`, which pandas writes as
  `0.85.1`, is not called a word any more.
- A dataset in memory without `aggregate` gives no warning about it any more. It said that `aggregate` names no column.
- Python: a dataset in memory with integers above 9007199254740991 as classes, groups or samples is refused with the solution: write
  them as text. The message was "must be exactly representable in JavaScript".
- `key` and `variable` at the root of a configuration name the array of the features only. The targets and the metadata
  were read from this array too, or refused when their file did not have it.
- Python: `target_names` beside `X` and `y` names the targets. The key had no effect. Two targets with one name are refused
  by these names, and not as "Duplicate identities".
- The only source of a dataset keeps the name that the user gives. It was always `spectra`, so a model could not see that
  the rows came from another instrument. `spectra` is the name of a source without one.
- The targets of a file keep the names of their columns, as `protein`. They were `y`, or `y0` and `y1`. A table without a
  header, and arrays without `target_names`, keep these.
- `read_dataset` refuses a sample id that several rows have, and a row without one, with its name or their number. A run
  refused them later as "Duplicate identities", and read a null as the name `None`.
- `name` of the rows that is null or blank is the default name.
- A metadata column whose name says `bio` and `sample`, or `sample` and `group`, and that has a repeated value, is
  proposed as the `repetition` of a folder, with `aggregate` by the median. The sample names of the spectra come first.
- Rust: `public_dataset::is_reserved` says whether IO writes a metadata column itself.
- Rust and Python: `check_paired` refuses targets or metadata that cannot be paired with the samples.
- A class label above 9007199254740991 is refused by its value. The message was
  "Classification label exceeds portable integer cap".
- `aggregate` that names a column gives `repetition`, and `repetition` gives `aggregate`, for files, arrays and datasets in
  memory alike. So `aggregate` alone keeps the rows of a sample in one fold, and a warning names the column when nothing
  else names the sample. `repetition: false` and `aggregate: false` turn each one off, but rows with the
  same `sample_id` stay in one fold.
- `aggregate: true` and `aggregate: "y"` are refused with one text: two samples can have the same target, so the target does not name them.
- `aggregate` without a column joins nothing and a warning says so, and a column that the metadata does not have is refused.
- Python: arrays by name, as `{"X": X, "y": y, "groups": groups, "sample_ids": names, "metadata": metadata}`, are a configuration.
  `declare_settings`, `sample_column` and `header_unit` give the rules of IO to a dataset in memory.
- A configuration reads `target` as `target_column`.
- The unit of a source of arrays has the names of `header_unit`, as `wavenumber`, and another one is refused.
- `partitions: unknown values in` a column names the values.
- `signal_type` of a configuration and of a request of `read_dataset` also takes `log(1/T)`, `preprocessed` and `unknown`,
  and reads the other names of a signal, as `A`, `%R`, `km` or `-log(R)`. An unknown name in a request is refused with the
  list. It was kept as it was written. `auto` in a request declares nothing. Python: `normalize_signal_type`.
- One table with names, a target and spectra, as `id;moisture;1000;1010`, is read with `target` of `read_dataset`
  or `target_column` of a configuration alone. A column of texts or dates is metadata, with a warning. It was refused, with an
  advice that did not work. A column of numbers that has a word as its name among wavelengths stays a feature,
  now with a warning.
- `metadata_columns` of a configuration, and `metadata` beside `target` in a request of `read_dataset`, name the columns
  of the spectra file that are metadata. The key was ignored.
- A Parquet file whose targets, or whose wavelengths, have several numeric types, as `int64` and `double`, is read as
  float64. It was refused with "Unsupported numeric source dtype".
- Rust: `read_dataset` gives the dataset of a run from one request: a file, a folder, a configuration in
  YAML or JSON, or the matrices of a host with `DatasetRows` as JSON. With files, the declared rows replace
  what the files say. `dataset_item` is its part without files, for a browser.
- `DatasetRows` takes `target_names`, `groups` as one value for each row or as the name of a column, and `folds` with
  their `fold_id`.
- Rust and Python: one function writes the record of a dataset for a training. In Rust, `load_rows` reads files, a
  configuration or tables of the host, and `dataset_rows::DatasetRows` takes what a host says about its
  rows: the sources, the rows of each partition, the targets, the columns of metadata, the
  repetition, the groups, the folds and the copies. Its `record` gives the record and the warnings, with the rules on
  sample names, missing targets, classes, groups and folds in one place. The numbers of the
  sources stay outside, as matrices of the host. Python: `load_rows`, `source_rows`, `target_columns`,
  `metadata_columns` and `dataset_item`.
- Sources that measured a sample another number of times, as twice by one instrument and three times by another, are joined
  by the name of the sample. `repetitions` of a dataset file, of a record and of `MultimodalDataset` says how: `mean`,
  `median`, `combinations` with a `limit` and a seed, `columns` or `rows`.
  In Python, `TensorSource` has `repetition_ids` and can repeat a sample.
  A `limit` is obeyed whatever the number of rows. Without it, more than 1,000,000 combinations are refused, with their number.
- Rust: `series` reads the packed series of different lengths of a record, without the hidden observations of
  absent samples, and writes a table in their place.
- Rust: `fold_rows` edits a record for the folds of a training: the groups that a fold keeps whole, the rows that
  leave the training and those of a held-out fold.
- A record can have rows without a group: those of one partition get one label. `complete_groups` gives the warning.
- Rust: `bands::unchecked_bands` says nothing about a training whose labels only count its columns.
- Rust: `bands::in_unit` gives the positions of an axis in `nm`, `um` or `cm-1`.
- Rust: `training_record` edits a dataset record before a training: it adds the rows of another
  record, renames the rows of a partition or takes them out, writes the target that an undeclared task learns, and cuts a target into classes.
- Rust and Python: `read_targets` reads the targets of a dataset in one place: the numbers in a text,
  the empty cells, the regression or classification that they mean, and the number of each class.
  The classes of the training come first, in order, then the new ones. A text among the numbers of a
  regression is a missing target, with a warning that names the rows, or a refusal on request.
  Python: `target_cells` writes the cells of any table for it.
- Rust and Python: `partition_columns` gives the columns of a file of a partition the order of the
  training, `band_positions` reads the positions in the names of the columns, and `bands_in` gives
  them in another unit. A unit that nobody declared is asked for by its name, `header_unit`.
- Python: `load(target="spectrodataset")` gives the partitions in the order train, val, test,
  predict, reads the columns of a partition by their names or positions with a warning for those
  left out, and gives no unit when no file declares one. The argument `align` is gone, and so is the
  way for a consumer without `set_identity_columns`. A source with several processings is refused
  by its name: such data stays available with `target="dataset_package"`, whose `findings` lists what the reading found.
- Python: `load(config, base_dir=...)` reads the files of keys such as `train_x`, and those of a JSON configuration, from that
  folder. It read them from the working directory or beside the configuration, and could load another file with the same name.
- Rust and Python: the rows of a training refuse an `aggregate.outlier_threshold` other than 0.95, the only one that
  the scores per sample use. It was lost without a word.
- A text among the spectra follows the declared policy for missing values. `remove_feature` kept its
  column, full of NaN, `remove_sample` kept its row and `replace` did not fill the cell.
  A date among the spectra is treated the same way. The Python oracle has the same rule.
- Python: a target with integers above 2**53 is refused, because the number of the record would
  make one class of two, also beside a missing cell or a decimal number. Give such labels as text.
  A date with a time and a duration are refused too. A `datetime.date` names a class by its text.
- Python: a date in a table of a configuration has the same text as in a record, `2024-01-31`. It
  was `2024-01-31 00:00:00`, so a model did not find its groups again in new rows.
- `copy_of` of a dataset record, optional, gives for each row the row that it copies, or `null`. A
  copy can only train, has the target, the origin and the fold of its row, and is never validated: its
  relation is an augmented one. Python: `dataset(..., copy_of=...)`.
- The record of a dataset keeps the missing values of a source. `null` is a missing cell of a
  `float32` or `float64` source, Python reads and writes it as NaN, and the package of the dataset
  marks it as not valid. It was refused. An infinite value stays refused, and so does a missing target.
- Python: `metadata_cells` writes a column of metadata as a record holds it. A date is its ISO text,
  the same one from NumPy, pandas and `datetime`, and NaN, NaT and an empty text are None. A frame
  given as a dataset writes its dates the same way: a midnight was `2024-01-31 00:00:00`.
- Rust: `bands` gives new rows the columns of a training. `take_training_bands` finds them by
  their coordinates or names, puts them in the order of the training and leaves the others out,
  with a warning. It refuses a missing band by its name, a column half a band step or more from
  its band, and another unit. Columns without names are read by position, with a
  warning when the training has names.
  `training_columns` gives the places of the columns alone.
- The record of a dataset has the partition `val`, as the files have. The training decides what these rows
  are, so a sample can have scans in `train` and in `val`. Such a record was refused: "Invalid partition".
- IO reads `.xls` workbooks, files in `.bz2` and `.xz`, and one file of a `.tar`, `.tar.gz`, `.tar.bz2` or `.tar.xz`:
  `member` chooses it, as in a `.zip`.
- Every language reads `.npy`, `.npz` and `.mat` files (MATLAB 4, 5 to 7 and 7.3), in a configuration, a
  list, a folder or alone, and the browser reads their bytes. `nirs4all-formats` decodes them, so Python needs neither
  SciPy nor h5py. Several sources can each read an array of one file. Only Python read them, in a
  configuration. An array of texts, as class names, is a column of text cells, and so are the characters and the
  cell arrays of texts of a MATLAB file.
- Rust: `SourcePayload::Arrays` holds the arrays of a decoded file.
- A source that takes its targets from another sheet, member or array of the file of the spectra has no
  warning about columns that are features and targets at once.
- `name_samples` names the rows of a table: a column with another value in each row, or their
  numbers `s0`, `s1`. It also leaves out the metadata columns that a record cannot hold, such as
  `partition`, and Python warns of each.
- Rust: the public dataset record has the operations that Core did itself. `join_sources` makes
  one matrix of all sources, with a column of presence for each one when samples lack a source.
  An image or a series becomes one row, and the words of a table become metadata.
  `declare_groups` writes the groups of metadata columns, and
  `samples_without_target` names the samples without a value for a target. The rows of one
  partition without a value in a column are one group, and `declare_groups` returns a warning.
- Rust: a file of folds can be YAML, with the entries of the JSON form. It was refused.
- A metadata column of a dataset record is text in every partition, also in one without any
  value for it. `emit` refused such a dataset: "metadata layout differs".
- Python: `dataset` accepts a source whose absent rows hold NaN. The record has zeros there.
- Dataset configurations accept the short forms of the Python SDK in every language: `folder`
  beside other keys, `files`, `sources` with one entry for each instrument, `variations`,
  `val_x`, `val_y`, `val_group` and `target_column`. `usecols`, `index_col`, `skiprows` and
  `nrows` act on delimited text and spreadsheets. `val` and `validation` are a partition of
  their own.
- `load` gives `findings`: the columns that a missing-value policy removed, the first text cell
  among the spectra, and a first row that looks like a lost sample.
- Python: a configuration can hold arrays and DataFrames.
- Python: `parse_fold_file` and `fold_file_format` read the fold files that a configuration
  names, and `detect_target_task` gives the task of targets that can be class names.
- **Breaking:** Python: a `SpectroDataset` receives the exact float64 values of the spectra,
  the processings and the targets, from files and from arrays. IO rounded the spectra to
  float32 before the SDK had them, and refused an explicit `float64` request. nirs4all 1.11
  stores float64. An explicit `float32` request still gives float32 values. Values that only
  float32 cannot hold, such as `1e300`, now load. An integer that float64 cannot hold
  exactly is refused, as in the package: it was rounded.
- **Breaking:** the storage option `consumer: "SpectroDataset"` is deleted, in Rust
  (`NumericStorageOptions`, `PrecisionOrigin::Consumer`), in the `storage` of the Python
  binding and in the `consumer` arguments of the reference implementation. Only the float32
  rounding above used it. The Rust functions `PrecisionRecord::select` and `validate`,
  `Matrix::with_storage` and `validate_storage`, and `Frame::coerce_numeric_with_storage` lose
  the arguments that served it. The field `consumer` of a precision record stays and is
  always null, so every package made without the option keeps its bytes and its fingerprints.
  A package made with the option is refused.
- The matrix projection of a public dataset record accepts class names in `y`, with
  `task_type: classification`. IO gives them positions from 0 and one list of names for all
  partitions: the training names in code point order, then the names that only other rows have.
  In JavaScript, `Dataset.fromSources` writes class names as text. Records with `int64` classes
  keep their package bytes. Booleans, empty names and text without `task_type` are refused with
  a message that says what to write. A masked label can hold any text; it is written empty.
- A public dataset record (v1, v2 and v3) accepts `metadata`: named text columns with one
  text or null for each sample, for example `{"site": ["north", "south"]}`. The columns
  go to the relations of the rows, where a recipe can branch on them. They are never
  features. Names that IO writes itself, such as `group_id`, are refused. A record without
  the key keeps its bytes and its fingerprint.
- Load the spectrum of decoded vendor records with several signals. Without a
  signal name, the first name in alphabetical order was loaded: for some OPUS and
  Ocean Optics files, the background or the dark reference of the instrument. The
  default is now the one of Formats 0.6, in Rust, Python and WebAssembly: a
  spectrum of the sample, and a reference only for a file that holds nothing else.
  All records of a file use the same signal; a record without it has missing
  values. `format.signal` selects another signal, and a name that is not in the file
  is refused with the list of its signals. Inference reads the same default signal.
- Python: a `SpectroDataset` receives the `id` of each source in `source_ids`, in the order
  of its blocks. nirs4all 1.11 reads new data with several sources by these names.
- `metadata` of a public dataset accepts numbers and booleans beside text and null, and a
  column named `sample_id` or `observation_id`. The relations hold their text: `2` and `2.0`
  both give `2`. When a column is named `sample_id`, IO writes its own identity in
  `io.sample_id`. Other datasets keep their bytes and fingerprints.
- `reshape_repetitions` puts the repetitions of each sample side by side, for `rep_to_sources`
  and `rep_to_pp`: one row for each sample and one source for each repetition.
- `on_unequal: pad` of these steps keeps the samples with fewer scans. The scans that they do not have are cells without
  a value, for an imputer or a model that reads missing values, and a warning names these samples. It was refused.

- A dataset record of 2,000 rows and 700 columns becomes a run package in half the time. IO
  no longer copies the record for each reading, finds the rows by a table of names, and
  `PackageProvider::from_built_source` and `DatasetPackage::built_projection` take a package
  that `public_dataset` has just made without making it again to compare the two. The receipt
  is the same. A package from elsewhere keeps the check (`from_package_source`).
- Python: `to_dict` writes a complete numeric array without reading it cell by cell.
- Use the Formats 0.6 series in the Rust crates, the bindings and the Python extras.
- Use the DAG-ML Data 0.4 series in the Rust crates and the Python extras.
- `infer` no longer proposes a spectral band as the target when the names of the bands
  hold numbers between 100 and 15000. For one table with
  spectra and a target before them, it proposed the last band as the target and the
  real target as a band: in Parquet and Excel files, with band names such as
  `1100nm`, `X1100`, `wl_1100` or `NIR.1100` (a matrix column written by R), and in CSV
  files where at most 90 % of the names are numbers.
  Columns named like a spectral axis are now bands, and the other numeric columns
  are targets, also when there are more than three. The row numbers that pandas and
  R write under an empty name are metadata. A warning says when the names do not
  settle the roles, and when only text columns stand beside the spectra. For an axis in
  micrometres, channel numbers from 1 or Raman shifts from 0, the last numeric column is
  still proposed as the target, with this warning. A target whose
  name is a number between the wavelengths (`2023`) is taken for a band: declare it. Beside
  a longer axis, three to nine numbered columns such as `yield_2019` are targets: declare a
  second spectral block that is so short. **Check
  the target of each model trained on an inferred proposal of one table**: a score
  that is far too good is a sign of this error. Rust: `infer_column_roles` takes the
  file name and the list of warnings.
- `infer` on one table no longer warns `unassigned files` about the table that it reads.
- `infer` on one table with spectra no longer proposes a year, a plot, a repetition, a
  block, a batch, a counter or a constant as a target beside a real one. A whole-number
  column with such a name is metadata, and so is a constant. Whole numbers that only count
  or hold years are metadata when another numeric column can be the target, and the
  proposed target, with a warning, when none can. Repeated whole numbers with an unknown
  name beside another target stay targets, with a warning. Each warning lists the proposed
  targets and the `columns` setting to edit. Without spectra, such a name is no longer
  proposed as the target.
- The index that pandas writes in Parquet (`__index_level_0__`) is metadata, not a target.
  So are row numbers under an empty name after rows were removed or shuffled.
- With several files, the Web proposal no longer says that a file of spectra has no target.
- The warning of `infer` about a table without a target shows the `columns` setting that
  declares a text column of classes as the target. It also names a column such as `reference`
  or `code` when it is taken as the identifier but has decimals or a few repeated numbers.
- The Web proposal keeps this warning when no file has a target.
- `infer` on a folder says once, not once for each partition, that the labels of the
  metadata files are in no other file. It is a warning when another file has an identifier
  or another number of rows, and a line of `recommendations` otherwise.
- `infer` on one table with a missing cell, for example one reference value, makes a proposal;
  it stopped with an NA error. With a separate file of targets, the task is proposed too.
  `load` keeps its rules: a missing target stays NaN, a missing spectral value is refused
  with its column and row. No loaded value changes.
- Load decoded spectra in which a wavelength repeats, such as an SVC `.sig` file
  that keeps the overlap of its detectors. They were refused with `ambiguous column
  name '975.6'`. X has all the points in the order of the file, and the axis has
  975.6 twice. In a column selector, the second point is `975.6#1`.
- **Breaking:** the name of a sample, observation, group or repetition is any text of 1 to
  128 characters, not blank, without control characters: `Blé dur 12`, `Lot 1 é/1`. It is
  never changed, so `Lot 1` and `Lot 1 ` are two names: `load` gives a warning when names of
  samples or groups differ only by spaces at the ends. It does not compare the two Unicode
  forms of an accent (`é` as one character or as two). They were refused with `Invalid primary
  identity` or `is not a dag-ml identifier`. A number or a date gives its text: `1e+16`,
  `2026-01-02 00:00:00`. The IDs of sources keep the letters of ASCII, digits, `_`, `-`
  and `.`. Names that were valid give the same bytes.
- Say what to do when the join key repeats in both sources, for example a
  `sample_id` with one row for each scan in the spectra and in the targets. The
  message names the key to declare, `[sample_id, scan]`, with a column that
  numbers the scans in both files, and `how: m:1` for one target for each sample.
  Such rows are still refused: their order does not say which scan is which.
- Read `aggregate: {by: site, method: median}` beside `train_x`, as beside `sources`.
  This documented form was refused.
- Python: the refusal of a YAML key that is not text names the key and says to write it
  in quotes. YAML reads `on` in `join: {on: id}` as true.
- Refuse the features of a source with `kind: lookup`. They were joined, then left
  out of X without a message. The message names the two forms to write: `kind: table`
  adds the values to X through the same join, and `role: metadata` keeps them as
  metadata. A lookup without `role`, used only to filter rows with `coverage: drop`,
  worked and is refused too if it has columns besides its key, because the default
  role is `features`: write `role: metadata`.
- Refuse a column name that is not text in `sample_index.observation_id`,
  `sample_index.repetition_id`, `sample_index.group_id`, `aggregate.by` and
  `repetition`, in Rust and Python. `group_id: 2` or `repetition: 2` was dropped
  without a message, and `aggregate: {by: 2}` averaged the rows by target value.
  Write `"2"`. `repetition: false` still declares no repetition.
- Refuse a `sample_index.group_id` or `sample_index.repetition_id` that is no
  metadata column and no target of the loaded data, and list these columns. A
  misspelt name was accepted without a message, so a host could believe that the
  groups were kept together. The root key `repetition` still gives a warning.
  When the name is only a join key, the message names the setting that keeps its values,
  as for `aggregate.by`.
- Refuse an `aggregate` by a name that is no metadata column and no target of the
  loaded data, and list these columns. This includes a feature, and a key that is not
  kept as metadata. The scores were left without aggregation. No name, `true` and `y`
  still mean the target value.
- Apply or refuse the options of a table written beside the loading parameters.
  `usecols`, `columns`, `skiprows` and `nrows` were ignored there, and the whole
  file was loaded. `columns` selects the columns of a Parquet file in both places;
  the others are refused with their name and the supported form, also at the root
  of a legacy dict, and so is a `header` row other than the first. A misspelt or
  unknown loading parameter is refused as well. An option that changes nothing,
  such as `skiprows: 0`, is accepted.
- Read `has_header: 0`, `1` and the texts `"false"`, `"true"`, `"no"`, `"yes"`,
  `"off"` and `"on"` as they are written, and refuse any other value. They were
  ignored: with `has_header: 0`, the first sample became the header.
- Read `header: null` (`None` in Python) as a file without a header, as pandas does.
  It counted as absent, so the first sample became the header without a message when
  both the spectra and the targets declared it.
- Read the decimal commas of an axis declared in nm or cm-1, as in the cells. The
  feature kept the name `1000,5`, without a coordinate. It is `1000.5` now;
  selectors still use the name written in the file.
- Read `na_values` and `keep_default_na` in loading parameters. They were
  ignored: with `na_values: [-999]`, the value -999 was loaded as a measurement.
  `na_values` lists the texts or numbers that mark a missing value, besides the
  built-in markers. `keep_default_na: false` keeps only the empty cell and the
  declared markers. The cells then follow `na_policy`.
- Refuse binary files such as `.npy`, `.npz` and `.mat` in the tabular reader.
  They were read as delimited text, which gave one feature with missing values
  and no error. Decode them first and supply arrays or decoded records.
- Read the member of a ZIP archive that the loading parameter `member` names, by
  its full name in the archive or its position. It was ignored: with
  `member: b.csv`, the spectra of `a.csv` were loaded. `format.member` is the same
  parameter. Sources can read different members of one archive, and a Parquet or
  `.xlsx` member is decoded as such.
- Refuse a ZIP archive that holds several data files when no `member` is named,
  and list them. The first entry was read, whatever it was: a table in a
  `README.txt` placed before the spectra was loaded as the spectra. Folders,
  hidden files, documentation and descriptions such as `metadata.json` are not data
  files, so an archive with a README and one table now loads the table. Archives
  with one entry load as before.
- Rust: `SourcePayload` has a new variant, `Members`, for several members of one
  archive. An exhaustive `match` outside this repository needs an arm for it.
- Refuse a configuration that names the same data in two ways, and name both keys.
  One of them was left out without a message: with `train_x` beside `files` or
  `variations`, only `train_x` was read, and `sources` beside `train_y`, `test_x`
  and `test_y` lost the targets and the test set. Two spellings of one key with
  different files, such as `test_x` and `val_x`, are refused too, and so is
  `targets` with a `path` beside `train_x`, which was not read. An empty key no
  longer hides its alias. The dataset configuration guide lists the pairs.
- Rust: `normalize_to_spec_dict` returns a `Result`.
- Refuse `usecols`, `columns` and `skiprows` in `params.format` for delimited text
  when they ask for another table than the one that is read. They were ignored:
  `usecols` loaded every column.
- Hand text classes to DAG-ML when the train and test files meet them in another
  order. Such datasets were refused with "target layout differs", although every
  partition carries its own class list.
- Keep the column named by `repetition` in the metadata when it is only the join
  key. Without the column, a host cannot keep the repeated measurements of a
  sample on one side of a split. A name that is in no source gives a warning.
- Name the keys without a match when a join is refused.
- Refuse a split that cannot be applied. `partitions` beside `train_x` keys or a
  source `partition`, and the key `partition` on the dataset, were ignored:
  rows declared as test rows were loaded as training rows. Spectra, targets or
  weights without a `partition` beside sources that declare one are refused too;
  they were dropped. A metadata source is still left out, now with a warning.
- Read `na_policy` and `na_fill_config` in loading parameters, and
  `na: <policy>`. They were ignored.
- Read `sheet_name` beside the other loading parameters, as the Python SDK
  writes it. It was ignored and the first worksheet was loaded.
- Refuse to pair files by position when both have a name column, such as `id`,
  that holds the same names in other rows. Targets were given to other spectra:
  with `train_x` and `train_y` keys, and in a folder with numeric names such as
  1.10 and 1.1 that cannot be told apart. Declare the column as the key. A
  confirmed `row_order` pairing is still accepted.
- Do not load `Xcal_MIR.csv` or `Ycal_max.csv` as metadata too. Their names
  contain `cal_m`, and the target became a metadata column. A file such as
  `Xcal_metadata.csv` beside `Xcal.csv` is metadata only. It was also loaded as a
  second spectral source.
- Do not take `X_values.csv` for a validation file. Its name contains `x_val`, and
  its rows were loaded as test rows. The file is now left out, as in the Python
  SDK, and a folder with only such files is refused.
- Apply a list in `train_x_params` or `test_x_params`, one mapping for each file,
  as the Python SDK does. It was ignored: a second file with decimal commas was
  read as missing values, and `has_header: false` lost the first sample. A list of
  another length is refused, and so is a list in `params` of a source. An empty
  list still takes the defaults: R writes an empty `list()` that way.
- Python: emit the messages of the loader as `UserWarning` for the targets
  `spectrodataset` and `dataset_package`. They were dropped.
- Refuse to load a folder that holds both validation and test files, as the
  Python SDK does. They were read as two sources of the same samples. `infer`
  leaves them unassigned, with a warning.
- Propose a classification task for a target column of text labels. It was
  proposed as a regression. The proposal looks at the first target, no longer at
  the sample names of the target file.
- Pass repeated origins on with declared groups or experimental units. Sample
  relations kept only the groups, so two rows of one origin could be placed in
  training and validation. They now also carry `io.origin_id`, and DAG-ML keeps
  such rows together. Other records keep their relations and fingerprints.
- Infer cm-1 for an axis that reaches beyond 3000 without a written unit. Mid
  infrared axes such as 400 to 4000, and near infrared axes beside a name or
  target column, were proposed in nm. All 24 curated datasets with a documented
  unit and such an axis are in cm-1. An axis with decimal commas and a short
  written unit such as `700cm-1` now also get their unit. A declared unit still
  wins.
- R: read `integer64` spectra, wavelengths and targets exactly, with or without
  the `bit64` package, and refuse values of 2^53 or more. They were read as
  numbers near zero.
- R: send declared numbers to IO with all their digits. A fill value of
  0.123456 was sent as 0.1235.
- Preserve declared sample, observation, group and repetition roles when
  Python materializes a `SpectroDataset`. Projecting a declared group or
  distinct specimen and observation identities now requires a consumer with
  `set_identity_columns`. Use a compatible consumer or request
  `target="dataset_package"` to retain the complete declaration.
- Accept a group that is in both the training and the test data of a multimodal
  dataset, such as the same plants at a later date. It was refused. The test rows are
  in no fold. In Rust, `warnings` of the loaded files or of the dataset package gives the
  number of shared groups; in Python, nirs4all gives it at the run. An origin or an
  independent unit in both, and folds that cut a group of the training data, stay refused.
- Python `load((X, y, split))` accepts explicit `val` labels
  as a separate partition. Validation rows remain distinct from test rows.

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
