# IO to DMD bridge

`SourceProvider::from_dataset` projects one exact source from the
`ImportedDataset` returned by `nirs4all_io::multimodal_import::load_multimodal_files`.
The original import DTO remains available to callers. Select each source
explicitly when an import contains several measurement families.

| IO profile | DMD representation | Values dtype and axis order |
|---|---|---|
| `timeseries_csv` | `series_mv` | f64, sample × time × variable |
| RGB `png_manifest` | `rgb_image` | u8, sample × height × width × RGB channel |
| Genetics `numeric_csv`, `vcf_gt_dosage` | `dosage_matrix` | f32, sample × variant, exact 0/1/2 dosage |
| Tabular `numeric_csv` | `tabular_numeric` | f64, sample × named feature, with per-cell validity |
| Hyperspectral cube | `cube_hwb` | u8, u16, u32, i16, i32, f32 or f64, sample × height × width × band |
| Public dataset v2 packed series | `series_mv` | f64 packed point × channel values, optional f64 time |
| Opt-in masked public dataset v3 packed series | `series_mv` | f64 packed point × channel values, optional f64 time and a cell-validity mask |
| Selected DatasetSpec metadata | `tabular_mixed` | Boolean, exact i64 and f64, text or declared categoricals |

Use the provider's envelope to construct the DMD materialization request,
then select sample IDs with `DagMlDataProvider::make_view`. The two owned
blocks returned by `tensor_blocks` have identical axes, shape, observation IDs
and sample IDs. The values use contiguous row-major little-endian bytes. The
validity block has one bool byte per element in the same order. A valid zero
has validity `1`. A missing measurement has validity `0`. Releases use the
ordinary DMD provider lifecycle.

`io.dataset_schema` carries the axes, including time coordinates and units,
variable names, RGB channel order, and variant identities. Its source stores
the importer provenance, including VCF allele and phase-loss information.
`io.import_projection` retains declaration provenance, original target
name, unit, ordered class vocabulary and the original import fingerprint.
The target block returns numeric values or exact class labels. Group IDs
and partition labels travel in the view identity records. A partition label
can select the declared rows with `DataView.partition`. The bridge makes no
fold assignments. Sample IDs align sources from the same import.
Observation IDs address individual rows of each source, and the envelope
fingerprints identify the selected content.

The provider requires one source row per imported sample. It refuses missing
or duplicate source rows, undeclared profile or geometry combinations and
selection of individual columns. A sample or group name is any text of 1 to
128 characters without control characters. The dense DatasetPackage provider remains a separate
entry point with its own supported payloads.

Use `SourceProvider::from_file_dataset` to project a source from an admitted
`nirs4all.multimodal-import.v2` manifest. Library hosts can enable
`native-materialize` with default features disabled. The same `cube_hwb` projection accepts
hyperspectral acquisitions from any bound decoder. Each source shares one
storage dtype, ROI origin, shape, ordered axes and normalized measurement
profile. The view preserves source presence, voxel validity, and per-sample
reader metadata and file provenance. Bad-band quality is separate from voxel
validity. An observed zero retains its own validity bit.

`SourceProvider::from_envi_source` also accepts an explicit ENVI recipe and
projects any embedded cohort by sample identity. `from_envi_regions` accepts
unlabeled ENVI windows read directly by the native facade. These entry points
refuse repeated binary content and incompatible measurement profiles. ENVI
header bytes may differ when the resolved calibration, axes and validity
declarations agree.

`SourceProvider::from_packed_dataset_v2` accepts the public IO v2 record and
selects one packed source. The DMD view keeps offsets, time units, channel
order and absent sequences. Packed v2 declares all stored measurements
observed. Masked scalar targets remain available through `multi_target_block`.
`SourceProvider::from_packed_dataset_v3` additionally preserves cell
validity in the same point order. The v2 entry point refuses v3 input.

`SourceProvider::from_package_metadata` selects ordered typed fields from
a joined DatasetSpec package, alongside its separate numeric feature
provider. Each column has its own validity mask. Supply a vocabulary to
declare categorical order explicitly. The bridge preserves observation IDs
for matching the table with the paired numeric source and retains the
package's target masks, sample weights and partition labels.

Run the standalone witness from the repository root:

```bash
cargo test --locked -p nirs4all-io-dagml --test imported_source
cargo test --locked -p nirs4all-io-dagml --test cube_region
cargo test --locked -p nirs4all-io-dagml --test file_manifest
cargo test --locked -p nirs4all-io-dagml --test existing_handoffs
```

The handoff witnesses cover reordered views, scientific metadata and
release. The packed and mixed routes require the DMD v1 source payload API.
