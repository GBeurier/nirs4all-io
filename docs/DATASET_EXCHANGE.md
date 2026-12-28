# Saving and reopening datasets

A builder can save a declaration or a dataset containing its values. Choose
the document matching the inputs and operation you want to repeat. IO validates
and materializes the data. A host separately decides whether a training or
diagnostic operation can run on that result.

| Document | Data and operation | Entry point |
| --- | --- | --- |
| DatasetSpec, `schema_version: 1` | References tables and the user's choices for joins, column roles, targets, missing values and deterministic partitions. Rebind the original named inputs to repeat the assembly. | Native `load`, CLI `load`, WASM `validate` and `assembleDataset`. The table builder downloads the canonical specification and can reopen it. |
| `nirs4all.multimodal-import.v1` | References named inputs and companions. Supports mixed cohorts of spectra, numeric tables, markers, fixed series and PNG images with one complete declared target. | Rust `load_multimodal_files` and WASM `assembleMultimodalFiles`. The public TypeScript declaration specifies the source options and typed results. |
| `nirs4all.multimodal-import.v2` | References named files. One cohort can carry independently masked targets, sparse sources, typed tables, variable-length series and format-declared hyperspectral regions alongside fixed-shape modalities. | Rust `load_file_manifest` and WASM `assembleFileManifest`. The saved-data page rebinds and validates the same declaration. |
| `nirs4all.dataset.v2` | Self-contained public dataset, including unequal-length series, row presence, independent identities and target validity. | Rust `normalize_dataset`; the public browser dataset module accepts v2. The bridge can expose an identity-selected packed series. |
| `nirs4all.dataset.v3`, masked packed series | Adds a boolean mask for packed measurement cells. An empty present sequence, an absent source row and a missing value at an observed time are distinct. | Rust `normalize_masked_ragged_dataset`, native Python `normalize_masked_ragged_dataset_json` and WASM `normalizeMaskedRaggedDataset`. The saved-data page edits and reopens this record. |
| `nirs4all.envi-regions.v1` | References an ENVI header, its named binary companion and a half-open rectangular window per sample. An optional embedded v2/v3 cohort must have exactly the same sample IDs. | Native `read_envi_regions`, WASM `assembleEnviRegions` for bound bytes and `assembleEnviRegionRanges` for a range reader. The saved-data page uses the range reader for large companions. |

IO also produces assembled output (version 3) and typed dataset packages (version
4). These version numbers belong to different contracts. For example, a consumer
of assembled output version 2 needs its own package pairing and tests before it
can accept version 3.

## Declaring partitions for NumPy inputs

Use `nirs4all_io.load((X, y, split), target="dataset_package")` with one exact
label per input row. Use `train`, `val`, `test`, or `predict` in the
one-dimensional `split` sequence. For example, `["val", "train", "val"]`
keeps input rows 0 and 2 in validation and row 1 in training, with no test
partition. Within each partition, features and targets retain their input
row order. Supply aligned `X` and `y` arrays. For explicit sample IDs, use a
DatasetSpec with a declared identity column and partition rules. IO
materializes these memberships. The execution owner decides how to use them
for fitting, selection and evaluation.

## Metadata columns

The `dataset` object of a public record can hold `metadata`, an object of named
columns with one value for each sample ID, in the order of `sample_ids`:

```json
"metadata": {"site": ["north", "south", null]}
```

A value is a text, a number, a boolean or null. The record keeps it as it is, and the
relations of the rows hold its text: `true`, `0.5`, and `2` for `2` and `2.0`. Write dates
as text. The columns are never features, groups or folds; a recipe can branch
on them. These names are refused, because IO writes them itself: `origin_id`,
`input_origin_id`, `group_id`, `independent_unit_id`, `repetition_id`, `partition`, `fold_id`
and each name that starts with `io.`.

## Text classes

A classification target can hold class names. Write them in `y` as they are, with
`task_type: classification`:

```json
"y": {"dtype": "<U5", "shape": [4], "values": ["wheat", "oat", "wheat", "zea"]},
"task_type": "classification"
```

The number in `<U5` is the length of the longest name, in code points. `object` is also
accepted. Do not sort or number the names in the host. IO does it once for all languages,
because some classifiers depend on the order of the classes:

- The names of the observed training rows come first, in code point order: `Zea`, `barley`,
  `oat`, `épeautre`. The names that only other rows have come after them, in the same order.
- The matrix package holds the position of each name, from 0, and the list of names in
  `categories`. All partitions share one list, and each target has its own.
- Names are compared exactly. `oat` and `oat ` are two classes, and so are the two Unicode
  spellings of `é`. The texts `1`, `2` and `10` stay text, in the order `1`, `10`, `2`.

For a missing label, set its `target_mask` to false; the text of that cell is not read. An
empty label that is not masked is refused. Booleans are refused too, because languages write
them in different ways: write them as text, or as 0 and 1. Classes given as `int64` keep
their numbers.

## Rebinding and validation

1. Save the document used for the successful assembly. In a saved file recipe,
   the referenced input bytes are supplied separately. Retain the original files
   and their relative directory layout.
2. In a new session, select the document and its inputs. An explicit file
   binding can map a relocated file to a logical input name. Two files with
   the same basename in different folders require their distinct relative names
   or explicit bindings.
3. Reassemble after replacing a file or editing a declaration. A successful
   schema validation establishes that the settings are admissible. A successful
   materialization establishes that those settings worked with the supplied
   bytes. A filename alone cannot establish that the bytes are the original.
4. Compare the output in the operation's declared representation. Preserve exact
   sample/observation IDs, sample order, axes, units, validity and partitions.
   For declared multimodal import, compare the dataset fingerprint as well. A
   diagnostic host may explicitly retain missing values or suppress aggregation.
   Keep the diagnostic specification alongside the user's original in that case.

## Typed views for analysis

The Rust IO–DMD bridge offers identity-selected views. Dense numeric values,
fixed-series tensors, RGB, dosage and ENVI cube regions, packed series and mixed
fields have different representations. Choose the supported projection for
the source. A tensor's row-presence flag and its per-cell validity mask carry
different information. Releasing a view or data handle follows the provider
contract. Native Rust access to a projection does not establish support in
every language binding.

Existing v1 declared import returns f64 values for images and dosages. The new
DMD projection preserves the declared image channel order and uses the named
representation's dtype. A change to an established operation's returned dtype,
shape, mask convention or identity requires an explicit compatibility decision.

See the [declared file import](MULTIMODAL_IMPORT.md), [ragged series](RAGGED_SERIES.md)
and [binding qualification](IO_XLG_QUALIFICATION.md) for the corresponding
operations and limits.

## Editing rows in memory

Added spectra and copies follow the source and band order of the first rows.
When both batches name their sources or columns, IO returns the order to use
and refuses a missing or ambiguous match. Without labels on one side, only
the positions are available, so supply the same order.

A unique metadata ID can name a row. If an edit makes that ID repeat, it
can identify a specimen with several scans. Explicit row names take precedence.
When a later batch supplies explicit names, the existing names become part of
that list because the record has one name for every row.
Tags belong to the view and do not enter the training record.

Targets and metadata can arrive in batches. A run requires one value per
original row in each supplied partition. A whole trailing partition may lack
targets or metadata, for example when adding spectra for prediction.
Copies take their original's target and metadata.
