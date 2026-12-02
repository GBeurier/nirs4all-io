/* tslint:disable */
/* eslint-disable */
// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
/** The declared v1 importer. Metadata row order defines the output sample order. */
export interface MultimodalAxis {
    values: number[];
    unit: string;
    kind: string;
}

export type MultimodalTimeReference = { kind: "relative_event"; event: string }
| { kind: "unix_epoch_utc" };

interface ImportSourceBase {
    id: string;
    label: string;
    file: string;
}

export type MultimodalImportSource = ImportSourceBase & (
| { modality: "spectroscopy"; profile: "numeric_csv"; sampleId: string; features: string[]; axis: MultimodalAxis }
| { modality: "tabular"; profile: "numeric_csv"; sampleId: string; features: string[] }
| { modality: "genetics"; profile: "numeric_csv"; sampleId: string; features: string[] }
| { modality: "genetics"; profile: "vcf_gt_dosage" }
| { modality: "image"; profile: "png_manifest"; shape: [number, number, 1 | 3] }
| { modality: "timeseries"; profile: "timeseries_csv"; sampleId: string; features: string[];
time: string; axis: MultimodalAxis & {kind: "time"};
variableUnits?: Record<string, string>; timeReference?: MultimodalTimeReference }
);

export interface MultimodalImportManifest {
    schema: "nirs4all.multimodal-import.v1";
    /** Descriptive case identifier. A host may expose a narrower set of cases. */
    caseId: string;
    name: string;
    metadata: {
        file: string; sampleId: string; target: string; targetUnit: string; group?: string; partition?: string;
    } & ({ targetKind?: "continuous" } | { targetKind: "categorical"; classes: string[] });
    sources: MultimodalImportSource[];
    provenance?: Record<string, unknown>;
}

export interface MultimodalImportedDataset {
    caseId: MultimodalImportManifest["caseId"];
    name: string;
    fingerprint: string;
    sampleIds: string[];
    groupIds?: string[];
    partitions?: string[];
    target: { name: string; unit: string; values: Float64Array }
    & ({ kind?: undefined } | { kind: "categorical"; classes: string[] });
    sources: {
        id: string; label: string; modality: MultimodalImportSource["modality"]; sampleIds: string[];
        representation: "signal_1d" | "tabular_numeric" | "series_mv" | "gray_image" | "rgb_image";
        shape: number[]; featureNames: string[]; axis?: MultimodalAxis;
        variableUnits?: Record<string, string>; timeReference?: MultimodalTimeReference;
        data: Float64Array; validity: Uint8Array; provenance: Record<string, unknown>;
    }[];
    alignment: { sourceId: string; matched: number; missing: number; refused: number }[];
    provenance: Record<string, unknown>;
}

/** Synchronous Formats decodeMultimodalBytes callback. IO validates the owner record. */
export type MultimodalDecoder = (profile: "vcf_gt_dosage" | "png8", bytes: Uint8Array, budget: number) => unknown;

/** The JSON text is passed verbatim. Values and masks use caller-owned JS typed arrays. */
export function assembleMultimodalFiles(manifestJson: string, files: {name: string; bytes: Uint8Array}[],
decode: MultimodalDecoder, maxDecodedBytes: number): MultimodalImportedDataset;

export interface HyperspectralWindow {
    rowStart: number;
    rowEnd: number;
    colStart: number;
    colEnd: number;
}

export interface EnviRegionRecipe {
    schema: "nirs4all.envi-regions.v1";
    sourceId: string;
    regions: { sampleId: string; header: string; payload: string;
    window: HyperspectralWindow }[];
    /** Existing public IO dataset v2 or v3 document with the same sample IDs. */
    cohort?: {
        dataset: Record<string, unknown>;
        origin_ids: string[];
        fold_ids: (string | null)[];
    } & ({schema: "nirs4all.dataset.v2"; schema_version: 2}
    | {schema: "nirs4all.dataset.v3"; schema_version: 3});
}

export type HyperspectralAxis = MultimodalAxis & {order: "ascending" | "descending" | "non_monotonic"};
export type EnviRegionAxis = HyperspectralAxis;

interface ImportedCubeRegion {
    shape: [number, number, number];
    origin: [number, number];
    dtype: "u8" | "i16" | "i32" | "f32" | "f64" | "u16" | "u32";
    /** Little-endian raw measurements. This is a byte array for every dtype. */
    values: Uint8Array;
    /** One bool byte per voxel, in the same H × W × band order. */
    validity: Uint8Array;
    rows: HyperspectralAxis; columns: HyperspectralAxis; bands: HyperspectralAxis;
    metadata: Record<string, unknown>;
    provenance: Record<string, unknown>;
}

export interface ImportedEnviRegion extends ImportedCubeRegion {
    sampleId: string;
}

export function normalizeEnviRegionRecipe(recipeJson: string): string;
export function normalizeMaskedRaggedDataset(recordJson: string): string;
/** Invoke the released Formats owner openWithSidecars callback with an explicit ROI. */
export function assembleEnviRegions(recipeJson: string, files: {name: string; bytes: Uint8Array}[],
openWithSidecars: (name: string, bytes: Uint8Array, sidecars: Record<string, Uint8Array>,
options: {single_record: true; rows: [number, number]; cols: [number, number]}) => unknown,
maxBytes: number): {sourceId: string; recipeJson: string; regions: ImportedEnviRegion[]};

export interface EnviCalibration {
    data_gain_values: number[] | null;
    data_offset_values: number[] | null;
    data_reflectance_gain_values: number[] | null;
    data_reflectance_offset_values: number[] | null;
    reflectance_scale_factor: number | null;
    fwhm: number[] | null;
    wavelength: number[] | null;
    wavelength_units: string | null;
    data_units: string | null;
    bad_band_list: number[] | null;
}

type EnviWindow = EnviRegionRecipe["regions"][number]["window"];

/** Return the Formats owner record and declared calibration for the window.
 * Check the selected shape against maxVoxels before decoding. The host must
 * bind immutable header and binary bytes to their exact logical names. */
export type EnviRangeDecoder = (header: string, payload: string, window: EnviWindow,
maxVoxels: number) => { record: unknown; calibration: EnviCalibration };

export function assembleEnviRegionRanges(recipeJson: string, read: EnviRangeDecoder,
maxBytes: number): { sourceId: string; recipeJson: string;
fileSha256: Record<string, string>; regions: CalibratedEnviRegion[] };

export type CalibratedEnviRegion = ImportedEnviRegion & { calibration: EnviCalibration };
export interface FileColumnDeclaration {
    name: string;
    dtype: "boolean" | "int64" | "float64" | "text" | "categorical";
    unit?: string | null;
    categories?: string[] | null;
}
export interface FileChannelDeclaration { name: string; unit?: string | null }
export interface FileHyperspectralRegion {
    sampleId: string;
    /** Logical input paths keyed by format-defined role. */
    files: Record<string, string>;
    /** Omit for a format that supports whole-scene selection. ENVI requires a window. */
    window?: HyperspectralWindow;
}
export type FileSourceDeclaration = { allowMissing?: boolean } & (
| { kind: "dense"; declaration: MultimodalImportSource }
| { kind: "typed_csv"; id: string; file: string; sampleId: string; columns: FileColumnDeclaration[] }
| { kind: "ragged_csv"; id: string; file: string; sampleId: string; time: string;
timeUnit: string; channels: FileChannelDeclaration[]; timeReference?: MultimodalTimeReference }
| { kind: "hyperspectral"; id: string; format: string; regions: FileHyperspectralRegion[] }
);
export interface FileManifest {
    schema: "nirs4all.multimodal-import.v2";
    name: string;
    metadata: {
        file: string; sampleId: string; group?: string; partition?: string; origin?: string;
        independentUnit?: string; repetition?: string; fold?: string;
        targets?: { column: string; unit?: string; classes?: string[]; allowMissing?: boolean }[];
    };
    sources: FileSourceDeclaration[];
    provenance?: Record<string, unknown>;
}

export interface ImportedHyperspectralRegion extends ImportedCubeRegion {
    profile: {
        calibration: Record<string, unknown> | null;
        dataIgnoreValue: number | null;
    };
}

export type FilePayload =
| { kind: "dense"; source: MultimodalImportedDataset["sources"][number] }
| { kind: "typed"; columns: { declaration: FileColumnDeclaration;
values: (number | bigint | string | boolean | null)[]; validity: boolean[] }[] }
| { kind: "ragged"; source: Record<string, unknown>; channels: FileChannelDeclaration[];
timeReference: MultimodalTimeReference | null }
| { kind: "hyperspectral"; regions: ImportedHyperspectralRegion[] };

export interface FileDataset {
    schema: string;
    name: string;
    manifestSha256: string;
    fingerprint: string;
    cohort: {
        sampleIds: string[];
        groupIds: string[] | null;
        partitions: string[] | null;
        originIds: string[] | null;
        independentUnitIds: string[] | null;
        repetitionIds: string[] | null;
        foldIds: (string | null)[] | null;
        targets: { name: string; unit: string | null; classes: string[] | null;
        values: (number | string | null)[]; validity: boolean[] }[];
    };
    sources: { id: string; presence: boolean[]; payload: FilePayload }[];
    fileSha256: Record<string, string>;
    provenance: Record<string, unknown>;
}

export function normalizeFileManifest(manifestJson: string): string;

export interface HyperspectralDecodeRequest {
    format: string;
    sampleId: string;
    files: Record<string, string>;
    window?: HyperspectralWindow;
}

/** Bind the exact named files and check the selected shape against maxVoxels before decoding.
 * ENVI accepts the Formats owner record and calibration. Other formats supply a common typed
 * region with a matching sample, format and full SHA-256 provenance for every file role. */
export type HyperspectralDecoder = (request: HyperspectralDecodeRequest, maxVoxels: number) =>
{ record: unknown; calibration: unknown } | { region: ImportedHyperspectralRegion & { sampleId: string } };

/** Supply hyperspectral files through the format callback. Other files use named complete bytes. */
export function assembleFileManifest(manifestJson: string, files: { name: string; bytes: Uint8Array }[],
decode: MultimodalDecoder, readHyperspectral: HyperspectralDecoder, maxBytes: number): FileDataset;



/**
 * Assemble a `DatasetSpec` into a materialized, target-agnostic dataset, fs-free.
 *
 * `files` = array of `{name, bytes}` — CSV/tabular bytes the formats layer won't
 * decode (y / metadata tables). `recordSets` = array of `{source, format?,
 * records}` — pre-decoded `nirs4all-formats` records (signals → X, targets,
 * metadata). `spec` = a `DatasetSpec` JSON string (typically `plan.resolved_spec`);
 * its source `input` strings must match the `name`/`source` of the supplied
 * sources (exact, then file-stem, then glob). Returns `AssembledDataset` as a
 * plain JS object (per-partition `blocks` with `x`/`y`/headers/metadata + `folds`).
 *
 * The owner full value carries exact assembled3 bytes and explicit masks.
 * The existing typed-array view is retained; its DTO/mask interoperability
 * requires separate stage4 qualification beyond this Rust type propagation.
 *
 * `index_file`/`folds.file` partitions are not browser-reachable here (no fs) and
 * raise an error — column/inline partitions and folds work.
 */
export function assembleDataset(files: any, record_sets: any, spec: string): any;

/**
 * Inspect each original table independently, retaining NA and assembler column names.
 * Per-file read refusals are returned in the descriptions; invalid arguments throw.
 */
export function describeTables(files: any, options: any): any;

/**
 * Infer a browser dataset plan from raw files and decoded spectral records.
 *
 * `files` must be an array of `{name, bytes}`. `recordSets` must be an array
 * of `{source, format?, records}` where records follow `nirs4all-formats`.
 */
export function inferDataset(files: any, record_sets: any, options: any): any;

/**
 * Infer a dataset plan from browser-provided files.
 *
 * `files` must be an array of `{name, bytes}` where `bytes` is a
 * `Uint8Array`. `options.conventions` can override the default
 * `nirs4all-classic` convention list.
 * `options.params` and exact-name `options.file_params` apply before inference reads.
 */
export function inferFiles(files: any, options: any): any;

/**
 * Infer a dataset plan from decoded spectral records.
 *
 * `recordSets` must be an array of `{source, format?, records}` where
 * `records` follows the JSON shape emitted by `nirs4all-formats`.
 */
export function inferRecords(record_sets: any): any;

/**
 * Materialize the same fs-free inputs as [`assemble_dataset`] and return the
 * canonical structural summary used by the native CLI and C ABI.
 *
 * Keeping this as canonical JSON (rather than a re-serialized JS object) makes
 * the cross-language qualification byte-exact and preserves source, sample,
 * observation, repetition, group, and fold provenance without host-side logic.
 */
export function loadSummary(files: any, record_sets: any, spec: string): string;

/**
 * Iterative, user-validatable dataset inference.
 *
 * Inputs mirror [`infer_dataset`] plus `options.confirmed` — an array of
 * `{kind, target, value, status?}` locks the user has accepted/overridden,
 * fed back so re-inference honours them. Returns a plain JS object
 * `{plan, proposals, spec, valid, validation_errors}` where `proposals` is the
 * list of still-open (and echoed confirmed) decisions to validate.
 */
export function proposeDataset(files: any, record_sets: any, options: any): any;

/**
 * Normalize a spec/config JSON string into the canonical `DatasetSpec` JSON.
 */
export function to_spec(spec_json: string): string;

/**
 * Validate a `DatasetSpec` JSON string; throws (rejects) when invalid.
 */
export function validate(spec_json: string): void;

/**
 * The wire-contract (crate) version string.
 */
export function version(): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly assembleEnviRegionRanges: (a: number, b: number, c: any, d: number) => [number, number, number];
    readonly assembleEnviRegions: (a: number, b: number, c: any, d: any, e: number) => [number, number, number];
    readonly normalizeEnviRegionRecipe: (a: number, b: number) => [number, number, number, number];
    readonly normalizeMaskedRaggedDataset: (a: number, b: number) => [number, number, number, number];
    readonly assembleDataset: (a: any, b: any, c: number, d: number) => [number, number, number];
    readonly describeTables: (a: any, b: any) => [number, number, number];
    readonly inferDataset: (a: any, b: any, c: any) => [number, number, number];
    readonly inferFiles: (a: any, b: any) => [number, number, number];
    readonly inferRecords: (a: any) => [number, number, number];
    readonly loadSummary: (a: any, b: any, c: number, d: number) => [number, number, number, number];
    readonly proposeDataset: (a: any, b: any, c: any) => [number, number, number];
    readonly to_spec: (a: number, b: number) => [number, number, number, number];
    readonly validate: (a: number, b: number) => [number, number];
    readonly version: () => [number, number];
    readonly assembleFileManifest: (a: number, b: number, c: any, d: any, e: any, f: number) => [number, number, number];
    readonly assembleMultimodalFiles: (a: number, b: number, c: any, d: any, e: number) => [number, number, number];
    readonly normalizeFileManifest: (a: number, b: number) => [number, number, number, number];
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
