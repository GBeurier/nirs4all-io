# IO to DMD bridge

`TensorSourceProvider::from_dataset` projects one exact source from the
`ImportedDataset` returned by `nirs4all_io::multimodal_import::load_multimodal_files`.
The original import DTO remains available to callers. Select each source
explicitly when an import contains several measurement families.

| IO v1 profile | DMD representation | Values dtype and axis order |
|---|---|---|
| `timeseries_csv` | `series_mv` | f64, sample × time × variable |
| RGB `png_manifest` | `rgb_image` | u8, sample × height × width × RGB channel |
| Genetics `numeric_csv`, `vcf_gt_dosage` | `dosage_matrix` | f32, sample × variant, exact 0/1/2 dosage |
| Native ENVI window | `cube_hwb` | u8, i32, f32 or f64, sample × height × width × band |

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
and partition labels travel in the view identity records.

The provider requires one source row per imported sample. It refuses missing
or duplicate source rows, undeclared profile or geometry combinations and
selection of individual columns. Sample and group identifiers must meet the
DMD identifier grammar. The dense DatasetPackage provider remains a separate
entry point with its own supported payloads.

With the bridge's `cli` feature, `TensorSourceProvider::from_envi_regions`
accepts unlabeled `EnviCubeRegion` records from
`nirs4all_io::materialize::read_envi_cube_region`. Supply one region per
sample and use the same ROI origin, shape, ordered axes and storage type
throughout. The band coordinates and units are represented in the source
schema. Each view identity carries its region's spatial metadata and file
provenance. The provider explicitly refuses ENVI types without an exact DMD
tensor dtype and regions with incompatible geometry.

Run the standalone witness from the repository root:

```bash
cargo test --locked -p nirs4all-io-dagml --test imported_source
cargo test --locked -p nirs4all-io-dagml --test cube_region
cargo test --locked -p nirs4all-io-dagml --test existing_handoffs
```

The existing handoff witness joins a mixed-type metadata table and spectra
through DatasetSpec and `PackageProvider`. It checks reordered numeric
features, metadata nulls, numeric weights, declared partitions and the target
mask. Mixed feature columns have no numeric matrix projection.

The packed v2 witness qualifies IO's offsets, channels, time coordinates and
row presence alongside the dense sibling's DMD identity view. It feeds an
explicitly chosen view of nonempty series into DMD numeric collation and
checks the coordinate and measurement padding masks. The packed v2 source
itself stays in IO. The matrix provider refuses it and the DMD collation
operation refuses empty rows.
