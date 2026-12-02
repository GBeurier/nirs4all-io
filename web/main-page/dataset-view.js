import { state } from "#main-page/state.js";
import { asInputList, baseName } from "#main-page/file-input.js";
import { auxiliaryAssembly } from "#main-page/assembly.js";

export function datasetView() {
  const ok = state.decoded.filter((d) => d.ok);
  const records = ok.flatMap((d) => d.records.map((r) => ({ ...r, __file: d.file })));
  const targets = targetPreview();
  const decodedTargetKeys = [];
  for (const record of records) {
    for (const key of Object.keys(record.targets || {})) {
      if (!decodedTargetKeys.includes(key)) decodedTargetKeys.push(key);
    }
  }
  const targetKeys = [...decodedTargetKeys, ...targets.keys.filter((key) => !decodedTargetKeys.includes(key))];
  const activeTarget = targetKeys.includes(state.activeTarget) ? state.activeTarget : targetKeys[0] || "";
  const signals = [];
  for (const record of records) {
    for (const name of Object.keys(record.signals || {})) {
      if (!signals.includes(name)) signals.push(name);
    }
  }
  const signal = state.activeSignal || signals[0] || "";
  const rows = records.map((record, i) => {
    const arr = record.signals?.[signal] || Object.values(record.signals || {})[0];
    const values = (arr?.values || []).filter(Number.isFinite);
    const axis = (arr?.axis?.values || []).map(Number).filter(Number.isFinite);
    const targetEntries = Object.entries(record.targets || {});
    const recordTarget = activeTarget && Object.prototype.hasOwnProperty.call(record.targets || {}, activeTarget)
      ? [activeTarget, record.targets[activeTarget]]
      : !activeTarget && targetEntries.length
        ? targetEntries[0]
        : null;
    const rowIndex = Number(record.metadata?.row_index ?? i);
    const partition = record.metadata?.partition || sourcePartition(record.__file) || "";
    const previewTarget = recordTarget ? null : targets.find(record, record.__file, rowIndex, partition, activeTarget);
    const targetKey = recordTarget?.[0] || previewTarget?.key || "";
    const target = recordTarget?.[1] ?? previewTarget?.value;
    return {
      index: i,
      record,
      values,
      axis,
      rowIndex,
      targetKey,
      target,
      targetSource: previewTarget?.source || "",
      partition,
      metadata: record.metadata || {},
      file: record.__file,
      signal: arr,
      // Hidden from the views that cannot draw a partial spectrum (see drawViz).
      missing: values.length !== (arr?.values || []).length,
    };
  }).filter((r) => r.values.length);
  const first = rows[0] || null;
  return {
    records,
    rows,
    signals,
    signal,
    axis: first?.axis || [],
    axisUnit: first?.signal?.axis?.unit || "",
    maxFeatures: rows.reduce((m, r) => Math.max(m, r.values.length), 0),
    targetKey: activeTarget || rows.find((r) => r.targetKey)?.targetKey || targets.keys[0] || "",
    targetKeys,
    targetValues: rows.filter((r) => r.target != null).map((r) => ({ key: r.targetKey, value: r.target, row: r })),
    targetPreviewValues: targets.values.filter((item) => !activeTarget || item.key === activeTarget),
  };
}

function targetPreview() {
  const spec = state.spec || state.plan?.resolved_spec || {};
  const assembly = auxiliaryAssembly()
    || (state.mode === "builder" && state.spec === state.workingSpec ? state.assembled : null);
  const byFileRow = new Map();
  const bySampleId = new Map();
  const values = [];
  const keys = [];

  // IO has already applied header detection, CSV quoting, column selection,
  // categorical encoding and joins. Project its materialized y values rather
  // than independently interpreting raw table bytes in the preview.
  for (const [partition, block] of Object.entries(assembly?.blocks || {})) {
    if (!block.y) continue;
    const headers = block.y_headers || [];
    const metadata = block.metadata?.columns || [];
    const idColumn = metadata.find((column) => column.name === spec.sample_index?.key)
      || metadata.find((column) => isIdColumn(column.name));
    const fileRows = [];
    for (const sourceId of block.source_ids || []) {
      const source = (spec.sources || []).find((item) => item.id === sourceId);
      const decoded = asInputList(source?.input).map((input) =>
        state.decoded.find((item) => item.ok && (item.file === input || baseName(item.file) === input)));
      // Row alignment is safe only when the materialized source retains every
      // decoded record. Otherwise use identity metadata, without guessing after
      // row filtering, aggregation or partitioning.
      if (!decoded.length || decoded.some((item) => !item)
          || decoded.reduce((count, item) => count + item.records.length, 0) !== block.n_samples) continue;
      let offset = 0;
      for (const item of decoded) {
        fileRows.push({ file: item.file, offset, count: item.records.length });
        offset += item.records.length;
      }
    }
    headers.forEach((key, column) => {
      if (!keys.includes(key)) keys.push(key);
      const categories = block.y_categorical?.[key]?.categories;
      for (let rowIndex = 0; rowIndex < block.n_samples; rowIndex++) {
        const raw = block.y.data[rowIndex * headers.length + column];
        if (Number.isNaN(raw)) continue;
        const value = categories ? categories[raw] : raw;
        if (value == null) continue;
        const item = { key, value, rowIndex, partition, source: "assembled targets" };
        values.push(item);
        const sampleId = idColumn?.values?.[rowIndex];
        if (sampleId != null && sampleId !== "") addAligned(bySampleId, String(sampleId), item);
        for (const file of fileRows) {
          if (rowIndex >= file.offset && rowIndex < file.offset + file.count) {
            addAligned(byFileRow, rowKey(file.file, rowIndex - file.offset), item);
          }
        }
      }
    });
  }

  return {
    keys,
    values,
    find(record, file, rowIndex, partition, key) {
      const sampleId = record.metadata?.sample_id || record.metadata?.id || "";
      if (sampleId) {
        const found = pickAligned(bySampleId.get(String(sampleId)), key);
        if (found) return found;
      }
      return pickAligned(byFileRow.get(rowKey(file, rowIndex)), key) || null;
    },
  };
}

function addAligned(map, key, item) {
  const id = String(key || "");
  const bucket = map.get(id) || new Map();
  bucket.set(item.key, item);
  map.set(id, bucket);
}

function pickAligned(bucket, key) {
  if (!bucket) return null;
  if (key && bucket.has(key)) return bucket.get(key);
  return bucket.values().next().value || null;
}

function rowKey(name, rowIndex) {
  return `${name || ""}\u0000${Number.isFinite(rowIndex) ? rowIndex : ""}`;
}

function isIdColumn(name) {
  return /^(sample[_ ]?id|sampleid|sample|id|name|code|ref(erence)?|key|index|.*_id|id_.*)$/i.test(String(name || ""));
}

function sourcePartition(fileName) {
  const src = (state.spec?.sources || []).find((s) => {
    const input = Array.isArray(s.input) ? s.input : [s.input];
    return input.includes(fileName);
  });
  return src?.partition || "";
}

export function sourceForFile(fileName) {
  const sources = state.spec?.sources || state.plan?.resolved_spec?.sources || [];
  return sources.find((s) => asInputList(s.input).some((input) => input === fileName || input === baseName(fileName))) || null;
}

export function chooseDefaultSignal() {
  const view = datasetView();
  if (!state.activeSignal || !view.signals.includes(state.activeSignal)) {
    state.activeSignal = view.signals[0] || "";
  }
}

export function chooseDefaultTarget() {
  const view = datasetView();
  if (!view.targetKeys.length) {
    state.activeTarget = "";
  } else if (!state.activeTarget || !view.targetKeys.includes(state.activeTarget)) {
    state.activeTarget = view.targetKey || view.targetKeys[0];
  }
}

export function avg(values) {
  return values.length ? values.reduce((a, b) => a + b, 0) / values.length : NaN;
}

export function numericStats(values) {
  const vals = values.filter(Number.isFinite);
  if (!vals.length) return { n: 0, min: NaN, mean: NaN, max: NaN };
  return {
    n: vals.length,
    min: Math.min(...vals),
    mean: avg(vals),
    max: Math.max(...vals),
  };
}
