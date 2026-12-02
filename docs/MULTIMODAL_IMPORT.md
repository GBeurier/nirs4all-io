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
be complete; partitions are `train` or `test`, and a group cannot cross them.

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

DMD stacking requires byte-identical ENVI headers bound to distinct
payloads. Formats 0.4 leaves some radiometric declarations in the original
header. The provider checks the header digest and records it with the agreed
wavelength units and parsed bad-band flags. Individual ROI decoding accepts
separate headers.

`normalizeEnviRegionRecipe` admits and canonicalizes a declaration before
file binding. Full replay also requires every declared file and a valid
owner window. `normalizeMaskedRaggedDataset` is the WASM forwarding method
for the separate public v3 record. It returns JSON text without narrowing integers
through a JavaScript numeric conversion.
Both methods return only data contracts. Host training eligibility has its
own checks.
