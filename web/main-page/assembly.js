import { state } from "#main-page/state.js";
import { io } from "#main-page/runtime.js";
import { fmtInt } from "#main-page/display.js";
import { asInputList, extOf } from "#main-page/file-input.js";
import { assemblyInputsForIo } from "#main-page/ingest.js";
import { canonicalSpecJson } from "#main-page/spec-json.js";

export function validateSpec({ materialize = true } = {}) {
  state.tableAssemblyError = null;
  if (state.specEditError) {
    state.validation = { ok: false, message: state.specEditError };
    return;
  }
  if (!io?.validate || !state.spec) {
    state.validation = state.spec ? { ok: false, message: "IO runtime unavailable" } : null;
    return;
  }
  try {
    canonicalSpecJson(state.spec);
    state.validation = { ok: true, message: "valid" };
    const assembly = auxiliaryAssembly({ materialize });
    if (assembly?.error) {
      state.tableAssemblyError = assembly.error;
      state.validation = { ok: false, message: assembly.error };
    }
  } catch (err) {
    state.validation = { ok: false, message: err.message || String(err) };
  }
}

export function auxiliaryAssembly({ materialize = false } = {}) {
  if (!io?.assembleDataset || !(state.spec?.sources || []).some((source) =>
    ["targets", "metadata", "weights"].includes(source.role)
      && asInputList(source.input).some((input) => ["csv", "tsv", "txt"].includes(extOf(input))))) return null;
  const { name, description, ...assemblySpec } = state.spec;
  const key = JSON.stringify(assemblySpec);
  const cached = state.auxiliaryAssembly;
  if (cached?.key === key && cached.decoded === state.decoded
      && cached.files.length === state.files.length
      && cached.files.every((file, index) => file === state.files[index])) return cached;
  if (!materialize) return null;
  const result = { key, decoded: state.decoded, files: [...state.files], blocks: null, error: null };
  try {
    const { files, recordSets } = assemblyInputsForIo();
    const assembled = assemblePreview(files, recordSets, state.spec);
    result.naAbort = assembled.naAbort;
    result.missing = missingValueSummary(assembled);
    // Retain only the table preview, not another copy of the large X matrices.
    result.blocks = Object.fromEntries(Object.entries(assembled.blocks || {}).map(([partition, block]) => [partition, {
      n_samples: block.n_samples, source_ids: block.source_ids,
      y: block.y, y_headers: block.y_headers, y_categorical: block.y_categorical, metadata: block.metadata,
    }]));
  } catch (err) {
    result.error = String(err?.message || err);
  }
  state.auxiliaryAssembly = result;
  return result;
}

// Missing values must not block exploration: when the spec's NA policy aborts,
// re-materialize the preview with missing values kept. IO then reports where
// they are, and the exported spec keeps the policy the user chose.
export function assemblePreview(files, recordSets, spec) {
  try {
    return io.assembleDataset(files, recordSets, JSON.stringify(spec));
  } catch (err) {
    const message = String(err?.message || err);
    if (!message.includes("na_policy is 'abort'")) throw err;
    const assembled = io.assembleDataset(files, recordSets, JSON.stringify(keepMissingValues(spec)));
    assembled.naAbort = message;
    return assembled;
  }
}

// Locate the missing (null) cells of IO's materialized preview, per partition
// and column, as 1-based sample positions.
export function missingValueSummary(assembled) {
  const lines = [];
  const report = (partition, label, isMissing, total) => {
    const rows = [];
    for (let row = 0; row < total; row++) if (isMissing(row)) rows.push(row + 1);
    if (rows.length) lines.push({ partition, label, rows, total });
  };
  for (const [partition, block] of Object.entries(assembled.blocks || {})) {
    (block.x || []).forEach((matrix, index) => {
      report(partition, `X ${block.source_ids?.[index] || index + 1}`, (row) => {
        for (let col = 0; col < matrix.n_cols; col++) if (Number.isNaN(matrix.data[row * matrix.n_cols + col])) return true;
        return false;
      }, matrix.n_rows);
    });
    (block.y_headers || []).forEach((header, col) => {
      report(partition, `y '${header}'`, (row) => Number.isNaN(block.y.data[row * block.y_headers.length + col]), block.n_samples);
    });
    for (const column of block.metadata?.columns || []) {
      report(partition, `metadata '${column.name}'`, (row) => column.values[row] == null, column.values.length);
    }
  }
  return lines;
}

export function missingRowsLabel(rows) {
  return `row${rows.length > 1 ? "s" : ""} ${rows.slice(0, 5).map(fmtInt).join(", ")}${rows.length > 5 ? ", ..." : ""}`;
}

function keepMissingValues(spec) {
  const aborts = (na, inherited) => na?.policy === "abort" || (inherited && (!na?.policy || na.policy === "auto"));
  const keep = (params, inherited) => aborts(params?.na, inherited) ? { ...params, na: { ...params?.na, policy: "ignore" } } : params;
  return {
    ...spec,
    params: keep(spec.params || {}, true),
    sources: (spec.sources || []).map((source) => ({
      ...source,
      params: keep(source.params, false),
      ...(source.variations ? { variations: source.variations.map((variation) => ({ ...variation, params: keep(variation.params, false) })) } : {}),
    })),
  };
}
