import { state } from "#main-page/state.js";
import { formats, io } from "#main-page/runtime.js";
import { asInputList, baseName, dirName, extOf } from "#main-page/file-input.js";
import { ENVI_CUBE_FORMAT, buildSidecarMap, inferenceExclusions, isInferenceExcluded, missingRequired, sidecarUsage } from "#main-page/file-diagnostics.js";

// Assembly reads generic delimited tables from bytes: IO's table loader owns
// their NA policy and row identity, whereas decoded records omit incomplete
// rows. Inference keeps the decoded records it is qualified with.
export function assemblyInputsForIo() {
  const { files, recordSets } = usableFilesForIo();
  const vendorSets = recordSets.filter((set) => set.format !== "delimited-text");
  const decodedNames = new Set(vendorSets.map((set) => set.source));
  return { files: files.filter((file) => !decodedNames.has(file.name)), recordSets: vendorSets };
}

export function usableFilesForIo() {
  const usableFiles = state.files.filter((file) => !isInferenceExcluded(file));
  return {
    files: usableFiles.map((f) => ({ name: f.name, bytes: f.bytes })),
    recordSets: recordSetsForIo(),
  };
}

export function annotateProbes() {
  for (const file of state.files) {
    file.probes = [];
    if (!formats?.probeBytes) continue;
    try {
      file.probes = formats.probeBytes(file.name, file.bytes) || [];
    } catch (err) {
      file.probeError = String(err.message || err);
    }
  }
}

export function annotateSidecars() {
  for (const file of state.files) {
    file.sidecars = [];
    if (!formats?.sidecarRequirements) continue;
    try {
      file.sidecars = formats.sidecarRequirements(file.name, file.bytes) || [];
    } catch (err) {
      file.sidecars = [{ role: "diagnostic_error", path: String(err.message || err), required: false, alternatives: [] }];
    }
  }
}

export function annotateEnviCubes() {
  const cubePaths = new Set();
  for (const file of state.files) {
    if (!file.probes.some((probe) => probe.format === ENVI_CUBE_FORMAT)) continue;
    const header = file.name.replace(/\\/g, "/");
    const stem = header.slice(0, header.lastIndexOf("."));
    for (const suffix of [".hdr", ".dat", ".img"]) cubePaths.add(stem + suffix);
    for (const requirement of file.sidecars) {
      if (requirement.format !== ENVI_CUBE_FORMAT || requirement.role !== "binary") continue;
      for (const name of [requirement.path, ...(requirement.alternatives || [])]) {
        cubePaths.add(dirName(header) + name.replace(/\\/g, "/"));
      }
    }
  }
  for (const file of state.files) {
    const name = file.name.replace(/\\/g, "/");
    file.enviCube = cubePaths.has(name) ||
      cubePaths.has(name.replace(/\.(hdr|dat|img)$/i, (_, ext) => "." + ext.toLowerCase()));
  }
}

export async function decodeFiles(step) {
  state.decoded = [];
  if (!formats) return;
  const usedAsSidecar = sidecarUsage();
  await step("Detecting target and metadata tables with nirs4all-io", 3);
  const auxiliaryTables = inferAuxiliaryTables();
  for (const [index, file] of state.files.entries()) {
    if (file.enviCube || usedAsSidecar.has(file.name) || auxiliaryTables.has(file.name)) continue;
    await step(`Decoding ${baseName(file.name)} (${index + 1}/${state.files.length})`);
    const missing = missingRequired(file);
    if (missing.length) {
      state.decoded.push({ ok: false, file: file.name, skipped: true, missing });
      continue;
    }
    try {
      const sidecars = buildSidecarMap(file);
      const records = Object.keys(sidecars).length
        ? formats.openWithSidecars(file.name, file.bytes, sidecars)
        : formats.openBytes(file.name, file.bytes);
      if (Array.isArray(records) && records.length) {
        state.decoded.push({ ok: true, file: file.name, records });
      }
    } catch (err) {
      state.decoded.push({ ok: false, file: file.name, error: String(err.message || err) });
    }
  }
}

// Tabular targets and metadata belong to IO's table loader, not the spectral
// reader. Ask IO for roles before decoding so text columns are not treated as
// wavelength headers and numeric metadata cannot become decoded spectra.
function inferAuxiliaryTables() {
  const tables = new Set();
  state.tablePlan = null;
  if (!io?.inferDataset || !state.files.length) return tables;
  try {
    const files = state.files.filter((file) => !file.enviCube);
    if (!files.length) return tables;
    const plan = io.inferDataset(files.map((f) => ({ name: f.name, bytes: f.bytes })), [], {});
    state.tablePlan = plan;
    for (const source of plan?.resolved_spec?.sources || []) {
      if (!["targets", "metadata", "weights"].includes(source.role)) continue;
      for (const input of asInputList(source.input)) {
        if (["csv", "tsv", "txt"].includes(extOf(input))) tables.add(input);
      }
    }
  } catch (_) {
    // Let the normal inference path report errors and retain format diagnostics.
  }
  return tables;
}

export async function inferDataset() {
  state.plan = null;
  if (!io?.inferDataset || !state.files.length) return;
  const usableFiles = state.files.filter((file) => !isInferenceExcluded(file));
  if (!usableFiles.length) {
    const exclusions = inferenceExclusions();
    const allNonSpectral = exclusions.length && exclusions.every((item) => item.kind === "non_spectral");
    state.plan = {
      blocked: true,
      overall_score: 0,
      structure: {
        value: allNonSpectral ? "non_spectral" : "format_refused",
        score: 1,
        evidence: ["Every file was excluded before dataset inference"],
        alternatives: [],
        ambiguous: false,
      },
      warnings: exclusions.map((item) => `${item.file}: ${item.reason}`),
      recommendations: [allNonSpectral
        ? "Add wavelength-indexed spectra or raw instrument exports; derived vegetation-index tables can be used only as auxiliary metadata/targets next to spectra."
        : "Use a browser-supported encoding/export for this format or add another spectral file that nirs4all-formats can decode."],
      resolved_spec: null,
    };
    return;
  }
  try {
    const recordSets = recordSetsForIo();
    // Without vendor records the inference request is the one already answered
    // by inferAuxiliaryTables; reuse it rather than re-reading every table.
    state.plan = !recordSets.length && usableFiles.length === state.files.length && state.tablePlan
      ? state.tablePlan
      : io.inferDataset(usableFiles.map((f) => ({ name: f.name, bytes: f.bytes })), recordSets, {});
    const exclusions = inferenceExclusions();
    if (exclusions.length) {
      state.plan.warnings = [
        ...(state.plan.warnings || []),
        ...exclusions.map((item) => `${item.file}: excluded from X inference (${item.reason})`),
      ];
    }
  } catch (err) {
    state.plan = { blocked: true, warnings: [`IO inference failed: ${err.message || err}`], resolved_spec: null };
  }
}

export function recordSetsForIo() {
  return state.decoded
    .filter((decoded) => decoded.ok && Array.isArray(decoded.records) && decoded.records.length)
    .map((decoded) => ({
      source: decoded.file,
      format: decodedFormat(decoded.records),
      records: decoded.records,
    }));
}

export function decodedFormat(records) {
  for (const record of records) {
    const format = record?.provenance?.format || record?.metadata?.format || "";
    if (format) return String(format);
  }
  return "";
}

export function defaultSpec() {
  return {
    schema_version: 1,
    name: "dataset",
    sources: state.files.map((file, index) => ({
      id: index === 0 ? "data" : `source_${index + 1}`,
      role: index === 0 ? "features" : "metadata",
      input: file.name,
    })),
  };
}
