# Declared multimodal file import

`nirs4all.multimodal-import.v1` is a separate explicit materialization operation,
not an alternative spelling of DatasetSpec V1. The pure core accepts named CSV
bytes plus neutral decoded assets. The native facade delegates non-spectral
bytes to Formats; the WASM binding calls the supplied synchronous Formats owner
decoder. No model, imputer, random partition, scaling or resize is fitted here.

Native: `multimodal_import::load_multimodal_files(manifest,files,tabular_limits,max_decoded_bytes)`.
WASM: `assembleMultimodalFiles(manifestJson,files,decode,maxDecodedBytes)`, where
`files` is `{name,bytes:Uint8Array}[]` and `decode(profile,bytes,budget)` is the
Formats `decodeMultimodalBytes` function. The caller owns file acquisition and
resource policy. New output C1 DTO has typed Float64 data/target buffers and
Uint8 validity buffers in WASM. Other existing bindings are not claimed here.

```json
{
  "schema": "nirs4all.multimodal-import.v1",
  "caseId": "genetics",
  "name": "my-dataset",
  "metadata": {"file":"metadata.csv","sampleId":"sample_id","target":"y","targetUnit":"a.u.","group":"material","partition":"set"},
  "sources": [
    {"id":"nir","label":"NIRS","modality":"spectroscopy","profile":"numeric_csv","file":"nir.csv","sampleId":"sample_id","features":["1000","1100"],"axis":{"values":[1000,1100],"unit":"nm","kind":"wavelength"}},
    {"id":"markers","label":"Genotypes","modality":"genetics","profile":"vcf_gt_dosage","file":"markers.vcf"}
  ],
  "provenance": {"description":"Declared import"}
}
```

All CSV files use comma-separated UTF-8, an explicit header and exact string ID
cells (including leading zeros). Metadata row order establishes canonical sample
order. Source row/header sample order may differ; assembly joins by identity.
Duplicate IDs, missing/extra source IDs, absent declared columns or rectangular
shape defects refuse. Optional metadata `group` and `partition` declarations must
be complete; partitions are `train` or `test`. A group can be in both: `warnings`
then gives the number of shared groups, as the test score measures new samples of
known groups.

`caseId` is a nonblank descriptive identifier in native and WASM IO.
Hosts can limit their published cases. For example, the Web laboratory
offers specific cases and checks the case ID before opening a workflow.
IO materialization does not establish that a host can execute a case.

## Column ownership and profile options

Names refer to the byte buffers supplied by the caller. Use one spelling per
file and distinct relative paths for different files. The importer refuses
declarations that differ only by ASCII case, slash style or dot segments.
The caller must avoid binding different logical names to the same physical asset.

A CSV can supply both metadata and measurements. On each named input file,
`features` may select measurement columns only. IO reserves the metadata target,
sample ID, group and partition, along with every source's sample ID and time
column in that file. For example, with `id,y,nir_1000` in one CSV, select
`nir_1000` as a feature when `y` is the target. A measurement named `y` in a
different named input is independent. A PNG mapping reserves its fixed
`sample_id` and `file` columns.

| Source profile | Applicable source options |
| --- | --- |
| `numeric_csv`, spectroscopy | `sampleId`, `features`, `axis` |
| `numeric_csv`, genetics | `sampleId`, `features` |
| `numeric_csv`, tabular | `sampleId`, `features` |
| `timeseries_csv` | `sampleId`, `features`, `time`, `axis`, optional `variableUnits` and `timeReference` |
| `png_manifest` | `shape` |
| `vcf_gt_dosage` | The decoder supplies sample and marker identities. |

IO rejects a value supplied for an inapplicable option. Errors identify the
source, named input and option or reserved column.

## Measurements and targets

The numeric profile requires explicit ordered `features` and its `sampleId`
column; spectral sources also require an independent finite monotonic axis,
unit and kind. Time-series sources (modality `timeseries`, for example the daily
weather before harvest or process sensor logs) are one multivariate series per
sample, declared with profile `timeseries_csv` in long format: one row per
(sample, time step), the declared `sampleId` and `time` columns, and one column
per variable listed in `features`. The source's own `axis` (`"kind": "time"`,
explicit unit such as `day`) declares the ordered time steps; every sample must
have each declared step exactly once, in any row order. The series assembles as
`series_mv` with shape `[time, variable]`, time-major per sample; missing
variable cells keep validity=false. Undeclared, repeated or missing time steps
refuse: nothing is resampled, interpolated or positionally repaired. For a series,
`featureNames` lists the variables (one per variable, not one per stored value); a
consumer that needs one name per stored column derives it from the time axis and
the variables in the time-major storage order. Genetics dosage CSV uses modality `genetics`, profile
`numeric_csv`, and accepts only 0/1/2 or declared missing tokens (`NA`, `N/A`,
`NaN` in any case, or empty). Missing source cells retain zero storage plus validity=false;
targets must be complete. No missing value is silently filled for training.

A general numeric table uses modality `tabular` and profile `numeric_csv`.
It is a separate measurement source and can accompany spectra, series or
other declared sources. It preserves the ordered column names, f64 values
and per-cell validity as `tabular_numeric`. Text fields require a typed
table route. For heterogeneous columns, use typed DatasetSpec roles and the
DMD bridge's explicitly selected `tabular_mixed` fields.

A series can declare `"variableUnits": {"rain": "mm", "air": "degC"}`.
Each key must exactly match a name in `features`. A variable omitted from
the map has no declared unit. To anchor relative coordinates, use
`"timeReference": {"kind": "relative_event", "event": "harvest"}`.
Coordinates are offsets from the named event for each sample in the axis
unit. Use `"timeReference": {"kind": "unix_epoch_utc"}` with axis unit
`"s"` for numeric Unix time. An absent reference leaves the time origin
unspecified. IO retains these fields in the source and includes them in its
fingerprint. The DMD bridge carries them in the source schema as
`io.variable_units` and `io.time_reference`. Earlier readers reject the
new fields as unknown.

Targets are numeric by default. A class target declares `"targetKind":
"categorical"` and its ordered `"classes"` vocabulary in the metadata
declaration; every target cell must equal one declared class exactly, and the
assembled `target` carries `kind: "categorical"`, `classes` and the class index
of each sample in `values`. The vocabulary is declared, never discovered from the
data. `classes` without the categorical kind, an undeclared or blank label,
duplicate classes, fewer than two classes and other kinds refuse. Without
`targetKind` (or with `"continuous"`) the output and fingerprint are unchanged.

Declared import v1 requires exactly one complete target across the cohort.
Leaving out `target`, declaring a list of targets or leaving target cells
blank is a validation error. Use DatasetSpec with explicit source roles for
unlabeled data or several target columns. The Rust DatasetPackage bridge
preserves per-target presence when the package has incomplete scalar
targets. Public dataset v2 supports masked targets, and the separately
versioned packed v3 route also preserves per-measurement series validity.
The native ENVI region operation permits unlabeled cube inputs.

`png_manifest` declares image modality, a fixed `shape:[H,W,C]`, and a mapping
CSV containing exactly `sample_id,file`. Files decode through Formats `png8`;
every image must match the declared shape and raw HWC layout. Grayscale C=1,
RGB C=3; no resize or colour transform. Decoder SHA-256 is checked against the
provided file bytes. VCF uses the explicit Formats `vcf_gt_dosage` profile and
preserves marker identities, masks and phase-discard provenance.

The import report carries matched/missing/refused identity counts and source
provenance. A complete-data training consumer must reject false validity cells;
an eventual training-fitted imputer belongs in Methods. The browser teaching
samples use this exact same operation. Synthetic examples are CC0 and created
offline in the Python SDK, with their seed/formulas/groups/units recorded.

The new `multimodal_cookbook` fixtures cover this operation's CATALOGUE separately
from the established DatasetSpec cookbook. Source tests are not execution proof;
run the owner and WASM gates before release.

## File-backed multimodal import v2

`nirs4all.multimodal-import.v2` binds several measurement families and one
cohort to the original files. Use `FileManifest::from_json` to admit the
declaration, `canonical_json` to save it, and Rust
`nirs4all_io::multimodal_import::load_file_manifest` to bind and materialize it.
The host supplies original bytes at their logical names and chooses tabular
and decoded byte limits. `load_file_manifest_with_ranges` takes the
other inputs and ENVI headers as bytes, plus a callback that opens each
immutable ENVI companion as a `Read + Seek` source by its exact logical name.
It applies `LoadLimits` before reading source data or allocating a region,
and reuses Formats admission for subsequent regions of the same scene. A
host can bind the original files in a different directory on reopen. A hash
covers the canonical declaration and the exact bound file digests. Replacing
an original triggers validation and produces a different fingerprint.

```json
{
  "schema": "nirs4all.multimodal-import.v2",
  "name": "Field measurements",
  "metadata": {
    "file": "cohort.csv", "sampleId": "id", "group": "plot", "partition": "set",
    "targets": [
      {"column": "protein", "unit": "%", "allowMissing": true},
      {"column": "grade", "classes": ["high", "low"], "allowMissing": true}
    ]
  },
  "sources": [
    {"kind": "typed_csv", "id": "soil", "file": "soil.csv", "sampleId": "id",
      "allowMissing": true, "columns": [
        {"name": "count", "dtype": "int64", "unit": "count"},
        {"name": "type", "dtype": "categorical", "categories": ["clay", "loam"]}
      ]},
    {"kind": "ragged_csv", "id": "weather", "file": "weather.csv", "sampleId": "id",
      "time": "minute", "timeUnit": "min", "allowMissing": true,
      "timeReference": {"kind": "relative_event", "event": "capture"},
      "channels": [{"name": "rain", "unit": "mm"}]},
    {"kind": "hyperspectral", "id": "capture", "format": "envi-standard-cube",
      "allowMissing": true, "regions": [
        {"sampleId": "plot-1", "files": {"header": "camera/plot.hdr", "binary": "camera/plot.dat"},
         "window": {"rowStart": 0, "rowEnd": 2, "colStart": 4, "colEnd": 9}}
      ]}
  ]
}
```

All IDs and labels use exact UTF-8 strings. The cohort CSV establishes sample
order. A declaration can omit `targets`, or specify any number of distinct
target columns. Each target has its own unit and optional ordered class
vocabulary and validity mask. `allowMissing` permits missing cells in that
column; the declared column itself must exist. Numeric targets and series
cells accept the numeric CSV missing tokens described above. An empty field
marks a missing categorical target or typed table cell. Text such as `NA`
in a typed text column remains literal.

Optional cohort roles are `group`, `partition`, acquisition `origin`,
`independentUnit`, `repetition` and `fold`. Declared partitions are `train`,
`test` or `predict`. Fold labels apply only to training samples. Origins and
independent units cannot cross declared partitions or folds. Groups cannot cross
folds; the `warnings` of the cohort count those in both `train` and `test`.
Repeated independent units require distinct repetition labels. Acquisition
origin is available in Rust DMD view metadata as `input_origin_id`; DMD's
lineage field is reserved for observation lineage. A DMD projection requires
every repeated origin or independent unit to belong to one provider group.

| Source declaration | Materialized representation |
| --- | --- |
| `{"kind":"dense","declaration":{…}}` | The v1 dense source options above. Spectra, dosage, PNG, numeric tables and fixed weather retain their shapes and masks. Every present fixed weather row has all declared time steps. |
| `typed_csv` | Ordered independently typed columns with optional units and per-cell validity. Types are `boolean` (`true`/`false`), `int64`, `float64`, `text` and `categorical`. Declare categorical vocabulary in storage order. |
| `ragged_csv` | Variable-length packed f64 values, exact per-point time coordinates, per-sample boundaries and presence, and channel validity. Rows are ordered by time within each sample, and duplicate times refuse. Channel units and time references remain attached. |
| `hyperspectral` | Exact typed and masked rows × columns × bands per present sample, with axes, provenance and a normalized measurement profile. |

Source-level `allowMissing` permits an absent sample row and defaults to
false. Unknown IDs, missing original files and ambiguous relative names
refuse. Each declared source needs at least one observation to establish its
measurement profile. The PNG index refers to logical input names relative to
the manifest root. The result carries row presence for every source. Dense assets and
hyperspectral regions store only present rows, typed tables use aligned nulls, and
packed series use empty segments with presence cleared. These policies keep
absent observations distinct from present observations with missing cells.

A hyperspectral source declares a `format` ID and one role-to-path `files` map
per present sample. File roles belong to the declared format. The existing
ENVI decoder uses `envi-standard-cube`, exactly the `header` and `binary`
roles, and an explicit half-open pixel window. A format that supports
whole scenes can omit the window. An unsupported format needs a host
decoder before the declaration can be materialized. The saved-data page
supports the ENVI format. Native hosts can pass their own decoder to
`load_file_manifest_with_hyperspectral_decoder`. It receives the declared
format, ordered file bindings and remaining byte budget, and returns
`BoundHyperspectral<HyperspectralCubeRegion>`.

For WASM, pass a synchronous hyperspectral callback to
`assembleFileManifest`. The callback receives
`({ format, sampleId, files, window? }, maxVoxels)` and checks the selected
extent against `maxVoxels` before decoding. Keep the referenced files
immutable while assembling. For ENVI, pass the Formats range reader's
`{ record, calibration }` response. For another format, pass
`{ region }` with the requested `sampleId` and the common hyperspectral
region fields. The materialized regions follow true entries of the source's
presence array in cohort order. Each carries shape, origin, dtype,
little-endian `Uint8Array` values, a bool-byte `Uint8Array` validity mask,
row/column/band axes, metadata, file provenance and `profile`. The profile
declares a calibration map or
`null` and a resolved `dataIgnoreValue` or `null`. Provenance identifies
the requested format and exact role, logical path and full SHA-256 for each
input file. A custom format uses the same manifest, output and provider
contracts. The standalone `nirs4all.envi-regions.v1` document has its own
established operations described below.

Rust `SourceProvider::from_file_dataset` projects a selected source with the
same cohort and all declared targets. Reordered views keep IDs, units, labels,
and masks. Dense and cube tensor projections include explicit row presence.
Mixed tables carry per-column masks and the relation metadata flag
`io.source_present`. Packed blocks carry offsets, time, sequence presence and
cell masks. The operation retains masked targets and has no training policy.
The bridge's `tests/fixtures/file-manifest-v2/manifest.json` fixture declares
typed, packed, ENVI, NIRS, PNG, VCF and fixed-weather sources in one saved
file. The v1 import above keeps its complete-target and source rules.

## Portable ENVI region source

`nirs4all.envi-regions.v1` saves explicit sample IDs, file bindings and
half-open windows for one ENVI source. A recipe contains no opened handles,
absolute paths or decoded cube bytes.

```json
{
  "schema": "nirs4all.envi-regions.v1",
  "sourceId": "cubes",
  "regions": [{
    "sampleId": "001",
    "header": "lab/scene.hdr",
    "payload": "lab/scene.dat",
    "window": {"rowStart": 1, "rowEnd": 2, "colStart": 1, "colEnd": 3}
  }]
}
```

Native Rust `materialize::read_envi_regions` takes the recipe JSON and
caller-owned named file bytes. WASM `assembleEnviRegions` accepts the same
JSON and named bytes, with the published Formats 0.4 `openWithSidecars`
callback. Bind each file to its exact logical name from any folder.
Only the selected companion in the header's directory is passed to the owner.
The host sets the byte budget. The browser verifies the decoded footprint
and bound file hashes. Both routes use the same Rust conversion to exact
little-endian typed storage, with one validity flag per voxel. Numeric ROI
values stay raw, and file provenance, spatial metadata and band units remain
available for each sample.

The optional `cohort` field takes an existing public dataset v2 or v3
document. IO normalizes that document using its declared version, requires
exactly the same sample IDs, and returns regions in cohort order. The
canonical recipe contains the normalized cohort. The resulting ENVI source
and the cohort's other sources retain their respective representations.
Hosts can align them by their sample IDs. Rust `SourceProvider::from_envi_source`
projects an admitted source to DMD. It checks stack geometry and storage
compatibility and carries the cohort's group IDs, repetition IDs, origin
labels, declared partitions, fold labels and masked scalar targets. Groups
must keep each repeated origin and independent unit together. Fold labels
remain data declarations on the relations. A SHA-256 digest of the canonical
recipe is part of the schema identity and projection provenance. The source
provider exposes one cube tensor and its validity. Other measurements stay
in the portable cohort document and may be projected separately.

DMD stacking compares the owner-decoded calibration and band-quality fields,
dtype, axes, shape and window origin. Harmless header differences can coexist.
Conflicting calibration or quality declarations identify the differing field.
The projection preserves uint8, int16, uint16, int32, uint32, float32 and
float64 as canonical little-endian arrays and preserves each scene's own
header and companion provenance.

`normalizeEnviRegionRecipe` admits and canonicalizes a declaration before
file binding. Full replay also requires every declared file and a valid
owner window. `normalizeMaskedRaggedDataset` is the WASM forwarding method
for the separate public v3 record. It returns JSON text without narrowing integers
through a JavaScript numeric conversion.
Both methods return only data contracts. Host training eligibility has its
own checks.
