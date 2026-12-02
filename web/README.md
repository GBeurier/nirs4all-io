# nirs4all-io web — browser dataset builder

Browser-only dataset builder using:

- `nirs4all-formats` WASM for spectroscopy/proprietary file decoding and format-owned sidecar declarations. The default bundle is built with HDF5/NetCDF, MATLAB/RData, and Parquet reader families enabled.
  The committed module comes from a Formats browser release. Its receipt
  records the version, source commit, lockfile and file hashes.
  [Release provenance](pkg/formats/provenance.json)
- `nirs4all-io` WASM for in-memory browser dataset inference (`inferDataset`), iterative proposals (`proposeDataset`), materialization (`assembleDataset`), and `DatasetSpec` validation.

## Two modes (nav toggle)

- **One-shot** (default): drop everything at once → `inferDataset` proposes a full
  `DatasetSpec` you can edit. This is the original flow, unchanged.
- **Iterative builder**: add files one at a time and **validate each inferred
  decision** before moving on. Each `proposeDataset` call surfaces the still-open
  decisions (structure, per-file role, partition, identity, **X↔Y pairing** by id
  or row count, signal/task type) as confirmable cards with alternatives and
  evidence. Confirming a decision feeds it back as a *lock* so the next inference
  honours it; a step timeline narrates the build, a "dataset so far" panel shows
  the working `DatasetSpec`, and a materialized preview (`assembleDataset`) shows
  the per-partition X/y shapes as you go.

Build the local WASM bundles:

```bash
./build-wasm.sh
```

For development, the modular page can be served from this directory:

```bash
python3 -m http.server 8080
```

Then open `http://localhost:8080/` from this directory. The page supports adding
files incrementally, selecting an entire folder, or dropping a folder when the
browser exposes directory entries. Relative paths are preserved so train/test
folders and same-directory sidecars can be inferred correctly. The sample
dataset exercises cumulative multi-file upload with `X_train`, `y_train`,
metadata, and test files. Proprietary files are decoded by `nirs4all-formats`;
each file row shows the best detected format/reader and decode errors when a
payload is not usable. Raw files and decoded records are then handed to
`nirs4all-io` as one dataset inference request.

The inference panel exposes the `DatasetPlan` evidence that matters when
checking an inferred dataset: file assignments, column/record roles, spectral
axis, browser inference parameters, warnings, and recommendations. The
`Dataset properties` form is pre-filled from `nirs4all-io` and edits the
canonical `DatasetSpec` fields for identity, repetitions, partitions/folds,
aggregation, sources, joins, column selectors, and loading parameters.
The JSON editor, clipboard, and download use the IO WASM canonical serializer.
JSON edits are applied when the editor loses focus; invalid drafts keep the last
accepted spec and disable export until corrected or reset. Form edits preserve
loading options authored in JSON, including NA fill settings.
The same panel also reads the `nirs4all-formats` WASM registry at runtime and
shows the compiled reader catalog, including optional HDF5/NetCDF, MATLAB/RData,
and Parquet support in the default bundle.
Files that a format reader explicitly refuses as non-spectral, such as PP
Systems derived vegetation-index products, are shown as format refusals and are
excluded from `X` inference so `nirs4all-io` does not fabricate a spectral
dataset from numeric metadata columns.

To generate the page intended for use without a server, build a single
standalone HTML file:

```bash
node make-standalone.mjs
```

The output is `dist/nirs4all-io-standalone.html`. It embeds the CSS, browser
modules, both WASM modules and sample files. Open it directly with `file://`
or copy it elsewhere without a local HTTP server.

## Main builder modules

`app.js` wires page events and coordinates file changes and rendering.
`builder.js` drives the iterative proposal loop. Both use the same owner
operations and page state. Focused modules live in `main-page/`.

| Area | Modules |
| --- | --- |
| WASM startup and file binding | `runtime.js`, `file-input.js`, `file-diagnostics.js`, `ingest.js` |
| DatasetSpec editing and preview assembly | `spec-form.js`, `spec-form-values.js`, `spec-json.js`, `assembly.js` |
| Files, inference evidence and charts | `file-view.js`, `inference-view.js`, `dataset-view.js`, `charts.js` |

Use the `#main-page/` import prefix for these modules. The served page maps
it to the module directory. The standalone generator embeds the same module
sources and resolves their imports without HTTP.

## Standalone smoke test

After generating `dist/nirs4all-io-standalone.html`, run the browser smoke test
with Playwright:

```bash
node tests/standalone-smoke.mjs
node tests/standalone-formats-smoke.mjs
node tests/standalone-all-samples-smoke.mjs
```

To check the served main page with the same smoke test, start the local HTTP
server and run:

```bash
N4IO_PAGE_URL=http://localhost:8080/ node tests/standalone-smoke.mjs
```

The smoke test also checks JSON editing, invalid-draft recovery, loading-option
preservation, and byte-exact canonical downloads and clipboard output.

If Playwright is not installed in this directory, point `PLAYWRIGHT_MODULE` at an
installed `playwright/index.mjs`. The test opens the standalone file through
`file://` and checks the sample dataset, sidecar alerts, folder upload,
reader-catalog display, Y histogram, and non-spectral format refusals.
For a non-sibling checkout such as a Git worktree, set `N4IO_FORMATS_ROOT` to
the exact `nirs4all-formats` source root for both the build and smoke commands.
`standalone-formats-smoke.mjs` additionally uploads real fixtures from the
sibling `nirs4all-formats/samples` directory, including single-file and sidecar
formats, to verify the full browser path from upload to `DatasetSpec`.
`standalone-all-samples-smoke.mjs` is the long-form audit: it discovers data
fixtures from `samples/`, `samples_local/`, `local_samples/`, and `new_samples/`
when those directories exist, groups known sidecars, and checks that every case
is either loaded into a valid `DatasetSpec` or refused explicitly by the UI. Set
`NIRS4ALL_ALL_SAMPLES_STRICT=1` to make decode refusals fail, and
`NIRS4ALL_ALL_SAMPLES_LIMIT=<n>` for a quick partial run.

## Dataset Builder page (`dataset-builder.html`)

A second page for **delimited text tables** (`.csv`, `.tsv`, `.txt`, `.dat`), served only (it needs the
vendored `pkg/io`, not a standalone build). The nirs4all-io WASM owner does the work: `describeTables`
(column list read exactly as the assembler reads it), `proposeDataset` with confirmed locks,
`validate`/`to_spec`, `assembleDataset`. The page keeps the original bytes and the complete owner
results, and the exported file is the owner-validated canonical `DatasetSpec`.

- **Column table.** Roles come from the owner's literal specification (owner guesses are labelled); your
  changes are written as `sources[].columns`/`role`, identity and pairing locks, `partitions`,
  `repetition`/`sample_index.repetition_id`/`group_id`, and `params`. The owner validates the result.
- **Missing values.** Only the owner vocabulary is offered (`auto`, `abort`, `remove_sample`,
  `remove_feature`, `ignore`, `replace` with a numeric value). The owner refuses cross-sample
  statistical fills (mean, median) and admits forward/backward fill within a sample; neither is offered here. When the owner aborts on missing data the preview is materialized with missing
  values kept and labelled; the exported specification keeps your policy. Ignored columns are not exempt
  from `abort`.
- **Refusals.** Every selected file is kept whatever its name (extensionless tables included); the owner's
  `describeTables` decides readability. A file the owner cannot read is listed with the owner's refusal, is
  never passed to `proposeDataset`/`assembleDataset`, and blocks export until removed.
  IO consults Formats for ENVI Standard headers and companions before attempting
  delimited decoding. Use the main builder for supported vendor spectra and
  Formats for ENVI cube reads.
- **Build.** `node build-dataset-builder.mjs --tgz <accepted nirs4all-ui .1 package> --node-modules <dir>`
  verifies the package digest and writes `vendor/ui-columns/`. Smoke: `node tests/dataset-builder-smoke.mjs`.
- **Saved specifications.** Open a downloaded DatasetSpec v1 with the original named
  table files. Select their folder to match relative paths, or bind a file explicitly
  to each reference. The reader sends the original JSON to IO and shows the materialized
  partitions. Replacing a file clears the result and requires a fresh assembly.
- **Parsing and deployment.** The page passes explicit per-file parsing options to
  `proposeDataset`. Serve this page over HTTP. Google Fonts and GoatCounter are optional
  network requests.

## Dataset documents (`saved-data.html`)

Open or edit a public Dataset v1/v2 record with embedded values, a file-backed
multimodal import manifest v1 or v2, or an ENVI region declaration. The page validates
public v1/v2 through IO's public JavaScript binding. File-backed manifests use
IO WASM and the Formats decoder. ENVI regions and Dataset v3 require the
corresponding WASM owner exports. The region example binds a header and payload,
selects two half-open windows and displays the returned dtype, extent and masks.
The file-backed v2 example combines a typed table, a variable-length weather
series and an ENVI region with optional sources and independently masked targets.

The download preserves the validated JSON. Embedded records contain their
values. File-backed declarations retain relative paths and require the original
inputs at replay. The browser does not verify that rebound bytes are original.
Changing JSON or a binding clears validation and disables download until the
owner validates again. The owner result is separate from the saved declaration.

The file-import and ENVI memory budget defaults to 64 MiB. Choose a whole
number from 1 to 4095 MiB, the range that fits the WASM unsigned 32-bit byte
parameter. The setting is local to the page and changing it invalidates the
result. The browser worker uses the Formats range reader for ENVI. The first
binding hashes the companion in bounded chunks. Window reads decode only
selected voxels. IO's byte budget covers bound ordinary input buffers and
estimated decoding and copies. Browser process memory also includes the
runtime, user interface and loaded WASM modules.

Run `node web/tests/saved-data-smoke.mjs` from the IO root with the vendored
browser assets. Set `PLAYWRIGHT_MODULE` to an installed Playwright module if
needed. Use `IO_WEB_ROOT` to test an isolated browser staging directory and
`IO_SAVED_DATA_EXTENSIONS=1` to require the ENVI range, masked packed and
file-backed v2 operations.
