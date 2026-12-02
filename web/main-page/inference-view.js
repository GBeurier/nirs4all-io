import { state } from "#main-page/state.js";
import { formatFeatures, formats } from "#main-page/runtime.js";
import { $, decisionLabel, esc, fmtInt, fmtNum, valueText } from "#main-page/display.js";
import { baseName } from "#main-page/file-input.js";
import { shortReader } from "#main-page/file-diagnostics.js";

export function renderInference() {
  const plan = state.plan;
  const score = plan?.overall_score;
  $("#scoreBadge").textContent = score == null ? "-" : fmtNum(score, 3);
  $("#scoreBadge").className = `pill ${score >= .75 ? "ok" : score >= .45 ? "warn" : ""}`;
  const decisions = [
    ["Structure", plan?.structure],
    ["Identity", plan?.identity],
    ["Signal", plan?.signal_type],
    ["Task", plan?.task_type],
  ];
  const warnings = plan?.warnings || [];
  $("#decisionList").innerHTML = renderReaderCoverage() + decisions.map(([label, d]) => {
    const value = d?.value ?? "-";
    const evidence = (d?.evidence || []).join(" ");
    return `<div class="decision"><strong>${esc(label)} <span class="pill">${esc(decisionLabel(value))}${d?.score != null ? ` ${fmtNum(d.score, 3)}` : ""}</span></strong><p>${esc(evidence || "No decision yet.")}</p></div>`;
  }).join("") + renderPlanEvidence(plan) + warnings.map((w) => `<div class="decision warn-decision"><strong>Warning</strong><p>${esc(w)}</p></div>`).join("");
}

function renderReaderCoverage() {
  if (!formats?.readerCatalog) return "";
  let catalog = [];
  try {
    catalog = formats.readerCatalog() || [];
  } catch (err) {
    return `<div class="decision warn-decision"><strong>Reader coverage</strong><p>${esc(err.message || err)}</p></div>`;
  }
  const features = formatFeatures(formats) || {};
  const featureText = [
    features.hdf5 ? "HDF5/NetCDF" : "",
    features.matlab ? "MATLAB/RData" : "",
    features.parquet ? "Parquet" : "",
  ].filter(Boolean).join(" · ") || "base readers";
  const readers = catalog.map((entry) => shortReader(entry.reader || "")).filter(Boolean);
  return `<div class="decision evidence-block reader-coverage">
    <strong>Reader coverage <span class="pill ok">${fmtInt(readers.length)} readers</span></strong>
    <p>${esc(featureText)}</p>
    <div class="reader-tags">${readers.map((reader) => `<span>${esc(reader)}</span>`).join("")}</div>
  </div>`;
}

function renderPlanEvidence(plan) {
  if (!plan) return "";
  const blocks = [];
  if (Array.isArray(plan.assignments) && plan.assignments.length) {
    blocks.push(`<div class="decision evidence-block">
      <strong>File assignments <span class="pill">${fmtInt(plan.assignments.length)}</span></strong>
      <div class="evidence-grid">${plan.assignments.slice(0, 10).map(assignmentChip).join("")}</div>
    </div>`);
  }
  if (Array.isArray(plan.columns) && plan.columns.length) {
    blocks.push(`<div class="decision evidence-block">
      <strong>Column / record roles <span class="pill">${fmtInt(plan.columns.length)}</span></strong>
      <div class="evidence-list">${plan.columns.slice(0, 8).map(columnEvidenceRow).join("")}</div>
    </div>`);
  }
  if (plan.axis && typeof plan.axis === "object") {
    blocks.push(`<div class="decision evidence-block">
      <strong>Axis <span class="pill">${esc(plan.axis.unit || "axis")}</span></strong>
      <p>${esc(axisSummary(plan.axis))}</p>
    </div>`);
  }
  const params = plan.params && typeof plan.params === "object" ? plan.params : {};
  const paramRows = planParamRows(params);
  if (paramRows.length) {
    blocks.push(`<div class="decision evidence-block">
      <strong>Parameters <span class="pill">${fmtInt(paramRows.length)}</span></strong>
      <div class="evidence-list">${paramRows.slice(0, 8).map(([key, value]) => `<div class="evidence-row"><span>${esc(key)}</span><small>${esc(value)}</small></div>`).join("")}</div>
    </div>`);
  }
  if (Array.isArray(plan.recommendations) && plan.recommendations.length) {
    blocks.push(`<div class="decision evidence-block">
      <strong>Recommendations</strong>
      ${plan.recommendations.slice(0, 4).map((r) => `<p>${esc(r)}</p>`).join("")}
    </div>`);
  }
  if (Array.isArray(plan.dropped_rows) && plan.dropped_rows.length) {
    blocks.push(`<div class="decision warn-decision"><strong>Dropped rows <span class="pill warn">${fmtInt(plan.dropped_rows.length)}</span></strong><p>${esc(JSON.stringify(plan.dropped_rows.slice(0, 3)))}</p></div>`);
  }
  return blocks.join("");
}

function assignmentChip(item) {
  if (item?.analysis && Array.isArray(item.assignments)) {
    return `<div class="evidence-chip"><strong>${esc(item.analysis)}</strong><span>${fmtInt(item.assignments.length)} assignments</span></div>`;
  }
  const ref = item?.ref || item?.name || "file";
  const parts = [item?.role, item?.partition, item?.source_index != null ? `#${item.source_index}` : ""].filter(Boolean);
  const evidence = Array.isArray(item?.evidence) ? item.evidence.join(" ") : "";
  return `<div class="evidence-chip" title="${esc(evidence)}">
    <strong>${esc(baseName(ref))}</strong>
    <span>${esc(parts.join(" · ") || "assigned")}${item?.score != null ? ` · ${fmtNum(Number(item.score), 3)}` : ""}</span>
  </div>`;
}

function columnEvidenceRow(item) {
  const ref = item?.ref || item?.analysis || "records";
  const chips = [];
  if (item?.record_roles) {
    for (const [role, values] of Object.entries(item.record_roles)) {
      if (Array.isArray(values) && values.length) chips.push(`${role}: ${values.slice(0, 4).join(", ")}${values.length > 4 ? " +" : ""}`);
    }
  }
  if (Array.isArray(item?.column_roles)) {
    const grouped = {};
    for (const col of item.column_roles) {
      const role = col.role || "unknown";
      (grouped[role] ||= []).push(col.col || col.name || "?");
    }
    for (const [role, cols] of Object.entries(grouped)) chips.push(`${role}: ${cols.slice(0, 4).join(", ")}${cols.length > 4 ? " +" : ""}`);
  }
  return `<div class="evidence-row">
    <span>${esc(baseName(ref))}</span>
    <small>${esc(chips.join(" · ") || JSON.stringify(item).slice(0, 140))}</small>
  </div>`;
}

function axisSummary(axis) {
  const range = Array.isArray(axis.range) ? `${fmtNum(Number(axis.range[0]), 5)} to ${fmtNum(Number(axis.range[1]), 5)}` : "";
  return [`${fmtInt(Number(axis.n))} points`, axis.unit || "", range, axis.source || "", axis.score != null ? `score ${fmtNum(Number(axis.score), 3)}` : ""].filter(Boolean).join(" · ");
}

function planParamRows(params) {
  const rows = [];
  for (const [key, value] of Object.entries(params || {})) {
    if (value == null) continue;
    if (key === "repetition" && typeof value === "object") {
      rows.push(["repetition", compactObject(value)]);
    } else if (key === "browser_dataset" && typeof value === "object") {
      rows.push(["browser dataset", compactObject(value)]);
    } else if (typeof value === "object" && !Array.isArray(value)) {
      rows.push([key, compactObject(value)]);
    } else {
      rows.push([key, valueText(value)]);
    }
  }
  return rows;
}

function compactObject(value) {
  return Object.entries(value || {})
    .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(",") : typeof v === "object" && v ? compactObject(v) : valueText(v)}`)
    .join(" · ");
}
