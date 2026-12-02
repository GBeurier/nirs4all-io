export const $ = (sel, root = document) => root.querySelector(sel);

export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

export const fmtInt = (n) => Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") : "-";

export const fmtNum = (n, d = 4) => Number.isFinite(n) ? Number(n.toPrecision(d)).toString() : "-";

// Displayed data values keep six significant digits: raw doubles expose float
// artifacts such as 0.30000000000000004.
export const fmtValue = (v) => typeof v === "number" ? fmtNum(v, 6) : String(v);

// WASM calls run synchronously on the main thread; yield one painted frame
// before each step so the progress indicator stays current on large datasets.
export async function showProgress(label, done, total) {
  $("#progress").hidden = false;
  $("#progressLabel").textContent = label;
  $("#progressBar").style.width = `${Math.round((100 * done) / total)}%`;
  await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
}

export function hideProgress() {
  $("#progress").hidden = true;
}

export function roleLabel(role) {
  return ({
    features: "X / spectra",
    targets: "y / targets",
    metadata: "metadata",
    mixed: "mixed records",
    weights: "weights",
    ignore: "ignored",
  })[role] || role;
}

export function decisionLabel(value) {
  return ({
    train_test_folder: "train/test",
    x_y_separate: "X/y files",
    single_combined: "single table",
    decoded_records: "decoded records",
    decoded_record_corpus: "decoded corpus",
    vendor_corpus: "vendor corpus",
    non_spectral: "non-spectral",
    format_refused: "format refused",
    unknown: "unknown",
  })[value] || value;
}

export function valueText(value) {
  if (value == null) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "bigint" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}

export function fmtBytes(n) {
  if (!n) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let v = n, u = 0;
  while (v >= 1024 && u < units.length - 1) { v /= 1024; u++; }
  return `${v >= 10 || u === 0 ? v.toFixed(0) : v.toFixed(1)} ${units[u]}`;
}

export function setStatus(text) {
  $("#status").textContent = text;
}
