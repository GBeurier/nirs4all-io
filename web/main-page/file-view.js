import { state } from "#main-page/state.js";
import { $, decisionLabel, esc, fmtBytes, fmtInt, fmtNum, roleLabel } from "#main-page/display.js";
import { asInputList, baseName, extOf } from "#main-page/file-input.js";
import { formatDecodeFailures, inferenceExclusions, isInferenceExcluded, missingSidecarAlerts, nonSpectralRefusals, shortError, shortReader, sidecarPresent, topProbe } from "#main-page/file-diagnostics.js";
import { decodedFormat } from "#main-page/ingest.js";
import { auxiliaryAssembly, missingRowsLabel } from "#main-page/assembly.js";
import { datasetView, numericStats, sourceForFile } from "#main-page/dataset-view.js";

export function renderShellState() {
  document.body.classList.toggle("has-dataset", state.files.length > 0);
}

export function renderKpis() {
  const view = datasetView();
  const spec = state.spec || state.plan?.resolved_spec || null;
  $("#datasetName").textContent = spec?.name || (state.files.length ? "browser dataset" : "No dataset loaded");
  const records = view.records.length;
  const features = view.axis.length || view.maxFeatures || 0;
  const targetKey = view.targetKey || "-";
  const score = state.plan?.overall_score;
  const targetItems = view.targetValues.length ? view.targetValues : view.targetPreviewValues;
  const targetStats = numericStats(targetItems.map((t) => Number(t.value)).filter(Number.isFinite));
  const targetUnit = targetStats.n
    ? `${fmtInt(targetStats.n)} values, mean ${fmtNum(targetStats.mean, 4)}`
    : view.targetKeys?.length ? "not numeric" : "not detected";
  const kpis = [
    { label: "Files", val: state.files.length, unit: bytesTotal(), acc: "var(--teal)" },
    { label: "Records", val: records, unit: records === 1 ? "spectrum" : "spectra", acc: "var(--cyan)" },
    { label: "Features", val: features || "-", unit: view.axisUnit || "channels", acc: "var(--indigo)" },
    { label: "Target", val: targetKey, unit: targetUnit, acc: "var(--amber)" },
    { label: "Inference", val: score == null ? "-" : fmtNum(score, 3), unit: decisionLabel(state.plan?.structure?.value || "waiting"), acc: "var(--green)" },
  ];
  $("#kpis").innerHTML = kpis.map((k) => `<div class="kpi" style="--accent:${k.acc}"><div class="k-label">${esc(k.label)}</div><div class="k-val">${esc(k.val)}</div><div class="k-unit">${esc(k.unit)}</div></div>`).join("");
}

export function renderDatasetMap() {
  const host = $("#datasetMap");
  if (!host) return;
  const sources = state.spec?.sources || state.plan?.resolved_spec?.sources || [];
  if (!sources.length) {
    host.innerHTML = `<div class="map-empty">No dataset structure inferred yet.</div>`;
    return;
  }
  const roles = ["features", "targets", "metadata", "mixed", "weights", "ignore"];
  host.innerHTML = roles
    .map((role) => {
      const items = sources.filter((src) => src.role === role);
      if (!items.length) return "";
      return `<div class="map-role">
        <div class="map-role-title">${esc(roleLabel(role))}</div>
        <div class="map-role-items">${items.map(sourceChip).join("")}</div>
      </div>`;
    })
    .join("");
}

export function renderDatasetAlerts() {
  const host = $("#datasetAlerts");
  if (!host) return;
  const missing = missingSidecarAlerts();
  const refusals = nonSpectralRefusals();
  const failures = formatDecodeFailures();
  const assembly = auxiliaryAssembly();
  const naWarnings = assembly?.missing || [];
  if (!missing.length && !refusals.length && !failures.length && !state.tableAssemblyError && !naWarnings.length) {
    host.innerHTML = "";
    return;
  }
  const blocks = [];
  if (naWarnings.length) blocks.push(`<div class="dataset-alert">
    <div class="alert-head"><strong>Missing values kept in the dataset preview</strong></div>
    <div class="alert-list">
      ${assembly.naAbort ? `<div class="alert-row alert-note">The current NA policy refuses these tables (${esc(assembly.naAbort)}) Choose an NA policy in Dataset properties before using this spec in a pipeline. Records with missing signal values are hidden from the spectra and heatmap views.</div>` : ""}
      ${naWarnings.map((item) => `<div class="alert-row">
        <span class="alert-path">${esc(item.label)}</span>
        <span>${esc(item.partition)}</span>
        <span>${fmtInt(item.rows.length)} of ${fmtInt(item.total)} samples</span>
        <span title="${esc(item.rows.join(", "))}">${esc(missingRowsLabel(item.rows))}</span>
      </div>`).join("")}
    </div>
  </div>`);
  if (state.tableAssemblyError) blocks.push(`<div class="dataset-alert refusal-alert">
    <div class="alert-head"><strong>Dataset assembly could not validate the tables</strong></div>
    <div class="alert-list"><div class="alert-row alert-note">${esc(state.tableAssemblyError)}</div></div>
  </div>`);
  if (missing.length) blocks.push(`<div class="dataset-alert">
    <div class="alert-head">
      <strong>${fmtInt(missing.length)} required companion file${missing.length > 1 ? "s" : ""} missing</strong>
      <button class="secondary alert-action" type="button" data-add-sidecars>Add files</button>
    </div>
    <div class="alert-list">
      ${missing.map((item) => `<div class="alert-row">
        <span class="alert-path">${esc(item.path)}</span>
        <span>for ${esc(item.primary)}</span>
        <span>${esc(sidecarRoleLabel(item.role))}</span>
        ${item.alternatives.length ? `<span>or ${esc(item.alternatives.join(" / "))}</span>` : ""}
      </div>`).join("")}
    </div>
  </div>`);
  if (refusals.length) blocks.push(`<div class="dataset-alert refusal-alert">
    <div class="alert-head">
      <strong>${fmtInt(refusals.length)} non-spectral file${refusals.length > 1 ? "s" : ""} excluded from X inference</strong>
    </div>
    <div class="alert-list">
      ${refusals.map((item) => `<div class="alert-row refusal-row">
        <span class="alert-path">${esc(item.file)}</span>
        <span>${esc(item.format || "format refusal")}</span>
        <span>${esc(item.reason)}</span>
      </div>`).join("")}
    </div>
  </div>`);
  if (failures.length) blocks.push(`<div class="dataset-alert refusal-alert">
    <div class="alert-head">
      <strong>${fmtInt(failures.length)} recognized format${failures.length > 1 ? "s" : ""} could not be decoded in this browser build</strong>
    </div>
    <div class="alert-list">
      ${failures.map((item) => `<div class="alert-row refusal-row">
        <span class="alert-path">${esc(item.file)}</span>
        <span>${esc(item.format || "format refusal")}</span>
        <span>${esc(item.reason)}</span>
      </div>`).join("")}
    </div>
  </div>`);
  host.innerHTML = blocks.join("");
}

function sourceChip(src) {
  const inputs = asInputList(src.input).map(baseName).join(", ");
  const partition = src.partition ? `<span>${esc(src.partition)}</span>` : "";
  const join = src.join?.right ? `<span>joins ${esc(src.join.right)}</span>` : "";
  const params = src.params?.header_unit ? `<span>${esc(src.params.header_unit)}</span>` : "";
  return `<div class="map-chip">
    <strong>${esc(src.id || src.role || "source")}</strong>
    <small>${esc(inputs || "no input")}</small>
    <div>${partition}${join}${params}</div>
  </div>`;
}

function fileSourceBadge(role) {
  return ({
    features: "X source",
    targets: "y source",
    metadata: "meta source",
    mixed: "mixed",
    weights: "weights",
    ignore: "ignored",
  })[role] || `${role} source`;
}

function sidecarRoleLabel(role) {
  return ({
    wavelength_sidecar: "wavelength axis",
    ground_truth_sidecar: "ground truth",
    header_sidecar: "header",
    binary_sidecar: "binary payload",
    data_sidecar: "data payload",
    qc_sidecar: "quality metadata",
    diagnostic_error: "diagnostic",
  })[role] || role.replace(/_/g, " ");
}

export function renderFiles() {
  $("#fileCount").textContent = state.files.length;
  const host = $("#fileList");
  if (!state.files.length) {
    host.innerHTML = $("#emptyFileList").innerHTML;
    return;
  }
  host.innerHTML = state.files.map((file) => {
    const sidecars = file.sidecars || [];
    const source = sourceForFile(file.name);
    const probe = topProbe(file);
    const tags = sidecars.map((req) => {
      const present = sidecarPresent(req);
      const cls = present ? "present" : req.required ? "missing" : "";
      const prefix = req.required ? "req" : "opt";
      return `<span class="sidecar ${cls}" title="${esc(req.reason || "")}">${prefix}:${esc(req.role)} ${esc(req.path)}</span>`;
    }).join("");
    const decoded = state.decoded.find((d) => d.file === file.name);
    const badge = decoded?.ok
      ? `<span class="pill ok">spectra</span>`
      : decoded?.missing?.length
        ? `<span class="pill err">missing sidecar</span>`
        : source
          ? `<span class="pill ok">${esc(fileSourceBadge(source.role))}</span>`
          : decoded?.error
            ? `<span class="pill warn">not used</span>`
            : probe
              ? `<span class="pill">${esc(probeLabel(probe))}</span>`
              : `<span class="pill">queued</span>`;
    const sourceMeta = source ? ` · ${source.role}${source.partition ? `:${source.partition}` : ""}` : "";
    const probeMeta = fileFormatMeta(file, decoded, probe);
    return `<div class="file-row">
      <div class="file-top"><div class="file-name" title="${esc(file.name)}">${esc(file.name)}</div>${badge}</div>
      <div class="file-meta">${fmtBytes(file.size || file.bytes.length)} · .${esc(extOf(file.name) || "file")}${esc(sourceMeta)}</div>
      ${probeMeta ? `<div class="file-probe">${probeMeta}</div>` : ""}
      ${tags ? `<div class="sidecars">${tags}</div>` : ""}
    </div>`;
  }).join("");
}

function probeLabel(probe) {
  return probe?.confidence ? String(probe.confidence) : "detected";
}

function fileFormatMeta(file, decoded, probe) {
  if (decoded?.ok) {
    const format = decodedFormat(decoded.records) || probe?.format || "decoded";
    const count = Array.isArray(decoded.records) ? decoded.records.length : 0;
    return `<span class="probe-format">${esc(format)}</span><span>${fmtInt(count)} record${count === 1 ? "" : "s"}</span>`;
  }
  const source = sourceForFile(file.name);
  if (source && ["targets", "metadata", "weights"].includes(source.role)
      && ["csv", "tsv", "txt"].includes(extOf(file.name)) && !isInferenceExcluded(file)) {
    return `<span class="probe-format">tabular input</span><span>${esc(source.role)} table</span>`;
  }
  if (decoded?.error) {
    return `<span class="probe-error">${esc(shortError(decoded.error))}</span>`;
  }
  if (file.probeError) {
    return `<span class="probe-error">${esc(shortError(file.probeError))}</span>`;
  }
  if (!probe) return "";
  const reader = shortReader(probe.reader);
  const reason = probe.reason ? `<span title="${esc(probe.reason)}">${esc(probe.reason)}</span>` : "";
  return `<span class="probe-format">${esc(probe.format || "detected")}</span><span>${esc(probe.confidence || "candidate")}</span>${reader ? `<span>${esc(reader)}</span>` : ""}${reason}`;
}

function bytesTotal() {
  return fmtBytes(state.files.reduce((sum, file) => sum + (file.size || file.bytes.length), 0));
}

export function datasetStatus() {
  if (!state.files.length) return "Waiting for files.";
  const refusals = nonSpectralRefusals();
  const failures = formatDecodeFailures();
  const exclusions = inferenceExclusions();
  if (state.files.every((file) => file.enviCube)) {
    return "ENVI Standard cube files require the Formats cube reader.";
  }
  if (exclusions.length === state.files.length) {
    if (refusals.length === state.files.length) {
      return `${state.files.length} file${state.files.length > 1 ? "s" : ""} loaded, but no wavelength-indexed spectra were detected.`;
    }
    return `${state.files.length} file${state.files.length > 1 ? "s" : ""} loaded, but nirs4all-formats could not decode ${state.files.length > 1 ? "them" : "it"} in this browser build.`;
  }
  if (refusals.length === state.files.length) {
    return `${state.files.length} file${state.files.length > 1 ? "s" : ""} loaded, but no wavelength-indexed spectra were detected.`;
  }
  const missing = missingSidecarAlerts();
  if (missing.length) {
    const names = missing.map((item) => item.path).slice(0, 3).join(", ");
    const more = missing.length > 3 ? `, +${missing.length - 3} more` : "";
    return `${missing.length} required companion file${missing.length > 1 ? "s" : ""} missing: ${names}${more}.`;
  }
  if (state.plan?.blocked) return state.plan.warnings?.[0] || "Dataset inference failed. Review the inference warnings.";
  if (state.tableAssemblyError) return `Dataset assembly failed: ${state.tableAssemblyError}`;
  const structure = decisionLabel(state.plan?.structure?.value || "unknown");
  const score = state.plan?.overall_score == null ? "" : `, io score ${fmtNum(state.plan.overall_score, 3)}`;
  const excluded = exclusions.length
    ? ` ${fmtInt(exclusions.length)} file${exclusions.length > 1 ? "s" : ""} excluded from X inference${failures.length ? ` (${fmtInt(failures.length)} decode failure${failures.length > 1 ? "s" : ""})` : ""}.`
    : "";
  return `${state.files.length} file${state.files.length > 1 ? "s" : ""} loaded. Structure: ${structure}${score}.${excluded}`;
}
