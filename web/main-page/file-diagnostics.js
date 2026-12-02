import { state } from "#main-page/state.js";
import { baseName, dirName, extOf } from "#main-page/file-input.js";

export const ENVI_CUBE_FORMAT = "envi-standard-cube";

export function missingSidecarAlerts() {
  const alerts = [];
  for (const file of state.files) {
    for (const req of missingRequired(file)) {
      alerts.push({
        primary: file.name,
        path: req.path || baseName(file.name),
        role: req.role || "sidecar",
        alternatives: (req.alternatives || []).filter(Boolean),
        reason: req.reason || "",
      });
    }
  }
  return alerts;
}

export function nonSpectralRefusals() {
  return state.files.map(nonSpectralRefusal).filter(Boolean);
}

function nonSpectralRefusal(file) {
  const decoded = state.decoded.find((d) => d.file === file.name);
  const probe = topProbe(file);
  const text = [probe?.format, probe?.reason, decoded?.error, file.probeError]
    .filter(Boolean)
    .join(" ");
  if (!/(non[- ]spectral|not wavelength-indexed spectra|derived vegetation-index|mass-spectrometry data, not NIRS spectroscopy)/i.test(text)) return null;
  return {
    kind: "non_spectral",
    file: file.name,
    format: probe?.format || "",
    reason: shortError(decoded?.error || probe?.reason || file.probeError || "not wavelength-indexed spectra"),
  };
}

function isNonSpectralRefusal(file) {
  return Boolean(nonSpectralRefusal(file));
}

export function formatDecodeFailures() {
  return state.files.map(formatDecodeFailure).filter(Boolean);
}

function formatDecodeFailure(file) {
  if (file.enviCube) return {
    kind: "decode_failure",
    file: file.name,
    format: ENVI_CUBE_FORMAT,
    reason: "ENVI Standard cube is unsupported as a tabular input. Use nirs4all-formats to read the cube.",
  };
  if (isNonSpectralRefusal(file)) return null;
  const decoded = state.decoded.find((d) => d.file === file.name);
  if (!decoded?.error) return null;
  const probe = topProbe(file);
  const confidence = String(probe?.confidence || "").toLowerCase();
  if (!probe || (confidence !== "definite" && !isBrowserUnsupportedDecode(decoded.error))) return null;
  return {
    kind: "decode_failure",
    file: file.name,
    format: probe.format || "",
    reason: shortError(decoded.error),
  };
}

function isBrowserUnsupportedDecode(error) {
  return /(Disabled feature at compile time|unsupported .*compression|browser build|WASM build)/i.test(String(error || ""));
}

export function inferenceExclusions() {
  return [...nonSpectralRefusals(), ...formatDecodeFailures()];
}

export function isInferenceExcluded(file) {
  return isNonSpectralRefusal(file) || Boolean(formatDecodeFailure(file));
}

export function topProbe(file) {
  return Array.isArray(file.probes) && file.probes.length ? file.probes[0] : null;
}

export function shortReader(reader) {
  return String(reader || "").split("::").filter(Boolean).pop() || "";
}

export function shortError(error) {
  return String(error || "").replace(/^Error:\s*/i, "").slice(0, 180);
}

export function sidecarUsage() {
  const used = new Set();
  for (const file of state.files) {
    for (const req of file.sidecars || []) {
      const found = findSidecar(req, file);
      if (found && shouldPreferPrimaryOverSidecar(file, found, req)) used.add(found.name);
    }
  }
  return used;
}

function shouldPreferPrimaryOverSidecar(primary, sidecar, req) {
  const role = String(req?.role || "");
  const primaryExt = extOf(primary.name);
  const sidecarExt = extOf(sidecar.name);
  if ((role === "header_sidecar" || role === "header") && sidecarExt === "hdr") return false;
  if (role === "binary_sidecar" || role === "binary" || role === "data_sidecar" || role === "data") return primaryExt === "hdr";
  if (role === "hdf5_payload") return primaryExt === "xml";
  return true;
}

export function missingRequired(file) {
  return (file.sidecars || []).filter((req) => req.required && !findSidecar(req, file));
}

export function sidecarPresent(req) {
  return state.files.some((file) => sidecarMatches(req, file.name));
}

function findSidecar(req, primary) {
  return state.files.find((file) => file !== primary && sidecarMatches(req, file.name));
}

function sidecarMatches(req, fileName) {
  const names = new Set([req.path, ...(req.alternatives || [])].filter(Boolean));
  const candidates = new Set([
    fileName,
    baseName(fileName),
    fileName.toLowerCase(),
    baseName(fileName).toLowerCase(),
  ]);
  for (const name of names) {
    if (candidates.has(name) || candidates.has(String(name).toLowerCase())) return true;
  }
  return false;
}

export function buildSidecarMap(primary) {
  const out = {};
  for (const req of primary.sidecars || []) {
    const file = findSidecar(req, primary);
    if (!file) continue;
    for (const key of sidecarKeys(req, file, primary)) out[key] = file.bytes;
  }
  return out;
}

function sidecarKeys(req, file, primary) {
  const raw = file.name.replace(/\\/g, "/");
  const rel = dirName(primary.name) && raw.startsWith(dirName(primary.name)) ? raw.slice(dirName(primary.name).length) : raw;
  const keys = new Set([raw, rel, baseName(raw), req.path, ...(req.alternatives || [])].filter(Boolean));
  for (const key of [...keys]) {
    keys.add(key.replace(/\.([^.\\/]+)$/, (_, ext) => "." + ext.toLowerCase()));
    keys.add(key.replace(/\.([^.\\/]+)$/, (_, ext) => "." + ext.toUpperCase()));
  }
  return [...keys];
}
