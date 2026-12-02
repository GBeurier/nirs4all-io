// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later

export function fmtInt(n) {
  return Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") : "-";
}

export function missingSummary(assembled) {
  const lines = [];
  const report = (partition, label, isMissing, total) => {
    const rows = [];
    let count = 0;
    for (let row = 0; row < total; row++) {
      if (!isMissing(row)) continue;
      count++;
      if (rows.length < 10) rows.push(row + 1);
    }
    if (count) lines.push({ partition, label, rows, count });
  };
  for (const [partition, block] of Object.entries(assembled.blocks || {})) {
    (block.x || []).forEach((matrix, index) => {
      report(partition, `X ${block.source_ids?.[index] || index + 1}`, (row) => {
        for (let col = 0; col < matrix.n_cols; col++) if (Number.isNaN(matrix.data[row * matrix.n_cols + col])) return true;
        return false;
      }, matrix.n_rows);
    });
    const width = (block.y_headers || []).length;
    (block.y_headers || []).forEach((header, col) => {
      report(partition, `y '${header}'`, (row) => Number.isNaN(block.y.data[row * width + col]), block.n_samples);
    });
    for (const column of block.metadata?.columns || []) {
      report(partition, `metadata '${column.name}'`, (row) => column.values[row] == null, column.values.length);
    }
  }
  return lines;
}

function blockView(part, block, assembled) {
  const sources = (block.x || []).map((matrix, index) => ({ id: block.source_ids?.[index] ?? `source ${index + 1}`, cols: Number(matrix.n_cols) || 0 }));
  const xCols = sources.reduce((sum, item) => sum + item.cols, 0);
  const rows = Number(block.n_samples);
  const yCols = block.y ? Number(block.y.columns.length) : null;
  const metaCols = block.metadata?.columns?.length || 0;
  const task = typeof assembled.task_type === "string" && assembled.task_type ? assembled.task_type : null;
  const stats = [
    { id: "samples", label: "Rows", value: fmtInt(rows), detail: "observations, not unique samples", tone: "default" },
    { id: "features", label: "X columns", value: fmtInt(xCols), detail: sources.length ? sources.map((item) => `${item.id}: ${fmtInt(item.cols)}`).join(" · ") : null, tone: "default" },
  ];
  if (yCols !== null) stats.push({ id: "targets", label: "y columns", value: fmtInt(yCols), detail: (block.y_headers || []).join(", ") || null, tone: "default" });
  const badges = [{ id: "partition", label: part, tone: "muted" }];
  if (task) badges.push({ id: "task", label: task, tone: "default" });
  return {
    id: `partition-${part}`,
    title: part,
    description: [yCols === null ? "no y" : null, metaCols ? `${fmtInt(metaCols)} metadata column${metaCols === 1 ? "" : "s"}` : null].filter(Boolean).join(" · ") || null,
    taskKind: "unknown",
    taskLabel: task || "Task not declared",
    sampleCount: Number.isFinite(rows) ? rows : null,
    sampleCountLabel: Number.isFinite(rows) ? `${fmtInt(rows)} rows` : null,
    featureCount: xCols,
    featureCountLabel: `${fmtInt(xCols)} columns`,
    targetCount: yCols,
    targetCountLabel: yCols === null ? null : `${fmtInt(yCols)} columns`,
    classCount: null,
    classCountLabel: null,
    spectralRangeLabel: null,
    splitCounts: [],
    splitSummaryLabel: null,
    tags: [],
    badges,
    stats,
  };
}

export function renderPartitionCards(assembled, mounts, container, mountPreview) {
  const parts = assembled ? Object.keys(assembled.blocks || {}) : [];
  for (const [part, mount] of [...mounts]) {
    if (!parts.includes(part)) { mount.handle.unmount(); mount.el.remove(); mounts.delete(part); }
  }
  for (const part of parts) {
    const view = blockView(part, assembled.blocks[part], assembled);
    const existing = mounts.get(part);
    if (existing) { existing.handle.update({ view }); continue; }
    const el = container.ownerDocument.createElement("div");
    el.dataset.partition = part;
    container.append(el);
    mounts.set(part, { el, handle: mountPreview(el, { view }) });
  }
}
