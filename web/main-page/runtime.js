export let formats = null;
export let io = null;

export async function initializeRuntime() {
  [formats, io] = await loadWasmModules();
}

async function loadWasmModules() {
  if (typeof window !== "undefined" && window.NIRS4ALL_STANDALONE?.loadWasmModules) {
    return window.NIRS4ALL_STANDALONE.loadWasmModules();
  }
  const [fmtMod, ioMod] = await Promise.all([
    import("../pkg/formats/nirs4all_formats_wasm.js"),
    import("../pkg/io/nirs4all_io_wasm.js"),
  ]);
  await Promise.all([fmtMod.default(), ioMod.default()]);
  return [fmtMod, ioMod];
}

function safeVersion(mod) {
  try { return mod.version(); } catch (_) { return "?"; }
}

export function runtimeLabel(formatsMod, ioMod) {
  const features = formatFeatures(formatsMod);
  const scope = features?.hdf5 && features?.matlab && features?.parquet ? "all readers" : featureList(features);
  return `formats ${safeVersion(formatsMod)} · ${scope || "runtime"} / io ${safeVersion(ioMod)}`;
}

export function runtimeTitle(formatsMod, ioMod) {
  const features = formatFeatures(formatsMod);
  const parts = [];
  if (features?.hdf5) parts.push("HDF5/NetCDF");
  if (features?.matlab) parts.push("MATLAB/RData");
  if (features?.parquet) parts.push("Parquet");
  const scope = parts.length ? parts.join(", ") : "base readers";
  return `nirs4all-formats ${safeVersion(formatsMod)} (${scope}); nirs4all-io ${safeVersion(ioMod)}`;
}

export function formatFeatures(formatsMod) {
  try { return formatsMod.features?.() || null; } catch (_) { return null; }
}

function featureList(features) {
  if (!features) return "";
  return Object.entries(features)
    .filter(([, on]) => on)
    .map(([key]) => key)
    .join("/");
}
