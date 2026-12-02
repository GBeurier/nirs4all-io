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
