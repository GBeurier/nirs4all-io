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
