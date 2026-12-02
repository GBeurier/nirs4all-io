import { state } from "#main-page/state.js";
import { io } from "#main-page/runtime.js";
import { $, setStatus } from "#main-page/display.js";

export function renderSpecActions() {
  for (const id of ["resetSpec", "copySpec", "downloadSpec"]) {
    const btn = $(`#${id}`);
    if (btn) btn.disabled = !state.spec || (id !== "resetSpec" && !state.validation?.ok);
  }
}

export async function copySpecJson() {
  if (!state.spec || !state.validation?.ok) return;
  const text = canonicalSpecJson(state.spec);
  try {
    if (!navigator.clipboard?.writeText) throw new Error("clipboard unavailable");
    await navigator.clipboard.writeText(text);
    setStatus("Canonical dataset JSON copied.");
  } catch (_) {
    const textarea = $("#specForm textarea[name='json']");
    textarea?.focus();
    textarea?.select();
    setStatus("Canonical dataset JSON is selected for copying.");
  }
}

export function downloadSpecJson() {
  if (!state.spec || !state.validation?.ok) return;
  const text = canonicalSpecJson(state.spec);
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const a = Object.assign(document.createElement("a"), {
    href: url,
    download: `${safeFileStem(state.spec.name || "dataset")}.nirs4all.json`,
  });
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  setStatus("Canonical dataset JSON downloaded.");
}

export function canonicalSpecJson(spec) {
  if (!spec || typeof spec !== "object" || Array.isArray(spec)) {
    throw new Error("DatasetSpec must be a JSON object");
  }
  if (!Array.isArray(spec.sources)) throw new Error("DatasetSpec.sources must be an array");
  if (!io) throw new Error("Wait for the IO runtime to finish loading");
  const raw = JSON.stringify(spec);
  io.validate(raw);
  const canonical = io.to_spec(raw);
  io.validate(canonical);
  return canonical;
}

export function specEditorJson(spec) {
  try {
    return canonicalSpecJson(spec);
  } catch (_) {
    return JSON.stringify(spec, null, 2);
  }
}

function safeFileStem(name) {
  return String(name || "dataset").trim().replace(/[^a-z0-9._-]+/gi, "_").replace(/^_+|_+$/g, "") || "dataset";
}
