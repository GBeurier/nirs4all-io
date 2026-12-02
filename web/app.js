import { state } from "#main-page/state.js";
import { formats, initializeRuntime, io, runtimeLabel, runtimeTitle } from "#main-page/runtime.js";
import { $, $$, esc, fmtInt, fmtNum, hideProgress, setStatus, showProgress } from "#main-page/display.js";
import { browserFileName, clearDrag, filesFromDataTransfer, hasDataTransferFiles, loadSampleFiles } from "#main-page/file-input.js";
import { annotateEnviCubes, annotateProbes, annotateSidecars, assemblyInputsForIo, decodeFiles, defaultSpec, inferDataset, recordSetsForIo, usableFilesForIo } from "#main-page/ingest.js";
import { datasetStatus, renderDatasetAlerts, renderDatasetMap, renderFiles, renderKpis, renderShellState } from "#main-page/file-view.js";
import { renderInference } from "#main-page/inference-view.js";
import { canonicalSpecJson, copySpecJson, downloadSpecJson, renderSpecActions, specEditorJson } from "#main-page/spec-json.js";
import { PARTITIONS, SIGNAL_TYPES, SOURCE_ROLES, renderSpecForm, renderValidationBadge } from "#main-page/spec-form.js";
import { nextSourceId, specFromForm } from "#main-page/spec-form-values.js";
import { assemblePreview, missingRowsLabel, missingValueSummary, validateSpec } from "#main-page/assembly.js";
import { chooseDefaultSignal, chooseDefaultTarget, datasetView } from "#main-page/dataset-view.js";
import { drawViz, renderSignalSelect, renderTargetSelect, renderVizTabs } from "#main-page/charts.js";

const runtimeReady = boot();

// The iterative builder uses the same page state and owner operations.
function exposeApp() {
  window.NIRS4ALL_APP = {
    state,
    getIo: () => io,
    usableFilesForIo,
    assemblyInputsForIo,
    recordSetsForIo,
    assemblePreview,
    missingValueSummary,
    missingRowsLabel,
    renderAll,
    drawViz,
    datasetView,
    chooseDefaultSignal,
    chooseDefaultTarget,
    defaultSpec,
    setStatus,
    esc,
    fmtInt,
    fmtNum,
    vocab: { SOURCE_ROLES, PARTITIONS, SIGNAL_TYPES, TASK_TYPES: ["auto", "regression", "binary", "multiclass"] },
  };
}

function setMode(mode) {
  if (mode !== "builder" && mode !== "oneshot") return;
  state.mode = mode;
  document.body.classList.toggle("mode-builder", mode === "builder");
  document.body.classList.toggle("mode-oneshot", mode === "oneshot");
  $$("#modeToggle [data-mode]").forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === mode));
  if (state.files.length) recompute();
  else renderAll();
}

async function boot() {
  exposeApp();
  wireUi();
  document.body.classList.add(state.mode === "builder" ? "mode-builder" : "mode-oneshot");
  renderAll();
  try {
    await initializeRuntime();
    $("#runtime").textContent = runtimeLabel(formats, io);
    $("#runtime").title = runtimeTitle(formats, io);
    $("#runtime").className = "runtime ok";
    setStatus("WASM ready. Add files to build a dataset.");
    return true;
  } catch (err) {
    $("#runtime").textContent = "wasm bundle missing";
    $("#runtime").className = "runtime err";
    setStatus(`WASM could not be loaded: ${err.message || err}. Run ./build-wasm.sh in web/.`);
    return false;
  }
}

function wireUi() {
  $("#pick").addEventListener("click", () => $("#fileInput").click());
  $("#pickFolder").addEventListener("click", () => $("#folderInput").click());
  $("#fileInput").addEventListener("change", async (event) => {
    await addFiles([...event.target.files]);
    event.target.value = "";
  });
  $("#folderInput").addEventListener("change", async (event) => {
    await addFiles([...event.target.files]);
    event.target.value = "";
  });
  $("#loadSample").addEventListener("click", loadSampleDataset);
  $("#reset").addEventListener("click", reset);
  $("#modeToggle")?.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-mode]");
    if (btn) setMode(btn.dataset.mode);
  });
  $("#resetSpec").addEventListener("click", resetSpecToInferred);
  $("#copySpec").addEventListener("click", copySpecJson);
  $("#downloadSpec").addEventListener("click", downloadSpecJson);
  const specForm = $("#specForm");
  specForm.addEventListener("submit", (event) => event.preventDefault());
  specForm.addEventListener("input", handleSpecInput);
  specForm.addEventListener("change", handleSpecInput);
  specForm.addEventListener("click", handleSpecClick);
  $("#datasetAlerts").addEventListener("click", (event) => {
    if (event.target.closest("[data-add-sidecars]")) $("#fileInput").click();
  });
  $("#signalSelect").addEventListener("change", (event) => {
    state.activeSignal = event.target.value;
    drawViz();
  });
  $("#targetSelect").addEventListener("change", (event) => {
    state.activeTarget = event.target.value;
    if (state.activeViz !== "scatter") state.activeViz = "targets";
    state.userVizSelected = true;
    renderKpis();
    renderVizTabs();
    drawViz();
  });
  $("#colorSelect").addEventListener("change", (event) => {
    state.colorBy = event.target.value;
    drawViz();
  });
  $("#sampleLimit").addEventListener("input", (event) => {
    state.sampleLimit = Number(event.target.value);
    drawViz();
  });
  $("#vizTabs").addEventListener("click", (event) => {
    const btn = event.target.closest("[data-viz]");
    if (!btn) return;
    state.activeViz = btn.dataset.viz;
    state.userVizSelected = true;
    renderVizTabs();
    drawViz();
  });

  let depth = 0;
  const drop = $("#drop");
  window.addEventListener("dragenter", (event) => {
    if (!hasDataTransferFiles(event.dataTransfer)) return;
    event.preventDefault();
    if (depth++ === 0) {
      document.body.appendChild(Object.assign(document.createElement("div"), { className: "drag-veil" }));
      drop.classList.add("drag");
    }
  }, true);
  window.addEventListener("dragover", (event) => {
    if (!hasDataTransferFiles(event.dataTransfer)) return;
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
  }, true);
  window.addEventListener("dragleave", (event) => {
    if (!hasDataTransferFiles(event.dataTransfer)) return;
    if (--depth <= 0) clearDrag();
  }, true);
  window.addEventListener("drop", async (event) => {
    if (!hasDataTransferFiles(event.dataTransfer)) return;
    event.preventDefault();
    depth = 0;
    clearDrag();
    await addFiles(await filesFromDataTransfer(event.dataTransfer));
  }, true);
  drop.addEventListener("click", (event) => {
    if (event.target.closest("button,input")) return;
    $("#fileInput").click();
  });
  drop.addEventListener("keydown", (event) => {
    if (event.target !== drop) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      $("#fileInput").click();
    }
  });

  window.addEventListener("resize", drawViz);
}

// A change to the bound input files starts here, before any byte is read or fetched:
// everything derived from the previous inputs (owner plan, proposals, working spec,
// assembly) is dropped and decision actions are refused until the owner has re-run.
// The confirmed locks are kept unless a file is replaced (see changeInputs).
function beginInputChange() {
  state.inputRevision += 1;
  state.inputBusy += 1;
  Object.assign(state, {
    plan: null, tablePlan: null, proposals: [], confirmedEchoes: [], spec: null, workingSpec: null,
    assembled: null, assembleError: null, auxiliaryAssembly: null, tableAssemblyError: null,
    specEditError: null, validation: null, builderError: null,
  });
  renderAll();
}

function endInputChange() {
  state.inputBusy -= 1;
  window.NIRS4ALL_BUILDER?.render(); // re-enable the decision list once nothing is pending
}

// Bind `load()`'s files (read or fetch) into state.files and re-run the owner. A failed
// read restores the derived state for the files that were already bound.
async function changeInputs(load, onError) {
  const epoch = state.inputEpoch;
  beginInputChange();
  let committed = false;
  let failure = null;
  try {
    const loaded = await load();
    if (epoch !== state.inputEpoch) { hideProgress(); return; } // reset() ran while reading
    let replaced = false;
    for (const file of loaded) {
      const idx = state.files.findIndex((f) => f.name === file.name);
      if (idx >= 0) { state.files[idx] = file; replaced = true; }
      else state.files.push(file);
    }
    // Decisions were validated against the old bytes of a replaced file: start over.
    const cleared = replaced && state.confirmed.length > 0;
    if (cleared) state.confirmed = [];
    state.inputRevision += 1;
    committed = true;
    await recompute();
    if (cleared) setStatus(`Input files were replaced, so earlier confirmed decisions were cleared and must be confirmed again. ${$("#status").textContent}`);
  } catch (err) {
    failure = err;
  } finally {
    endInputChange();
  }
  if (!failure) return;
  hideProgress();
  if (!committed && state.files.length) await recompute().catch(() => {});
  onError(failure);
}

async function addFiles(files) {
  if (!files.length) return;
  if (!await runtimeReady) return;
  const label = `${files.length} file${files.length > 1 ? "s" : ""}`;
  await changeInputs(async () => {
    setStatus(`Reading ${label}...`);
    await showProgress(`Reading ${label}`, 0, 1);
    return Promise.all(files.map(async (file) => ({
      name: browserFileName(file),
      size: file.size,
      lastModified: file.lastModified,
      bytes: new Uint8Array(await file.arrayBuffer()),
    })));
  }, (err) => {
    state.validation = { ok: false, message: err.message || String(err) };
    renderValidationBadge();
    renderSpecActions();
    setStatus(`Files could not be loaded: ${err.message || err}`);
  });
}

async function loadSampleDataset() {
  if (!await runtimeReady) return;
  await changeInputs(loadSampleFiles, (err) => {
    setStatus(`Sample dataset unavailable: ${err.message || err}`);
  });
}

// Recomputations yield between steps, so serialize them: a drop during a long
// load must not interleave with the run that is still reading state.
let recomputeQueue = Promise.resolve();

function recompute() {
  recomputeQueue = recomputeQueue.then(runRecompute, runRecompute);
  return recomputeQueue;
}

async function runRecompute() {
  // A newer input change (started, committed or reset) makes this run's results
  // stale: stop without publishing; that change queues its own run.
  const revision = state.inputRevision;
  const stale = () => revision !== state.inputRevision;
  state.specEditError = null;
  state.tableAssemblyError = null;
  state.auxiliaryAssembly = null;
  state.assembled = null;
  state.assembleError = null;
  // Each IO pass reads every table, so it weighs more than one file decode.
  const total = state.files.length + 10;
  let done = 0;
  const step = (label, weight = 1) => {
    const shown = showProgress(label, done, total);
    done += weight;
    return shown;
  };
  try {
    await step("Reading file signatures");
    annotateProbes();
    annotateSidecars();
    annotateEnviCubes();
    await decodeFiles(step);
    if (stale()) return;
    if (state.mode === "builder" && window.NIRS4ALL_BUILDER) {
      await step("Proposing dataset decisions with nirs4all-io", 6);
      if (stale()) return;
      await window.NIRS4ALL_BUILDER.runProposeCycle();
      return;
    }
    await step("Inferring the dataset structure with nirs4all-io", 3);
    if (stale()) return;
    await inferDataset();
    state.spec = state.plan?.resolved_spec ? structuredClone(state.plan.resolved_spec) : null;
    await step("Assembling tables and checking missing values with nirs4all-io", 3);
    if (stale()) return;
    validateSpec();
    chooseDefaultSignal();
    chooseDefaultTarget();
    const view = datasetView();
    if (!state.userVizSelected && (view.targetValues.length || view.targetPreviewValues.length)) state.activeViz = "targets";
    setStatus(datasetStatus());
    renderAll();
  } finally {
    hideProgress();
  }
}

function reset() {
  state.inputEpoch += 1; // a read still in flight must not bring its files back
  state.inputRevision += 1;
  state.files = [];
  state.decoded = [];
  state.plan = null;
  state.tablePlan = null;
  state.spec = null;
  state.activeSignal = "";
  state.activeTarget = "";
  state.activeViz = "spectra";
  state.userVizSelected = false;
  state.validation = null;
  state.specEditError = null;
  state.tableAssemblyError = null;
  state.auxiliaryAssembly = null;
  state.confirmed = [];
  state.proposals = [];
  state.confirmedEchoes = [];
  state.steps = [];
  state.workingSpec = null;
  state.assembled = null;
  state.assembleError = null;
  state.builderError = null;
  $("#fileInput").value = "";
  setStatus("Waiting for files.");
  renderAll();
  window.NIRS4ALL_BUILDER?.reset();
}

function renderAll() {
  renderShellState();
  renderKpis();
  renderDatasetMap();
  renderDatasetAlerts();
  renderFiles();
  renderInference();
  renderSpecActions();
  renderVizTabs();
  renderSignalSelect();
  renderTargetSelect();
  renderSpecForm();
  drawViz();
  window.NIRS4ALL_BUILDER?.render();
}

function resetSpecToInferred() {
  if (!state.files.length) return;
  state.specEditError = null;
  state.spec = state.plan?.resolved_spec ? structuredClone(state.plan.resolved_spec) : defaultSpec();
  validateSpec();
  chooseDefaultTarget();
  setStatus("Dataset spec reset to the latest nirs4all-io inference.");
  renderAll();
}

function handleSpecInput(event) {
  if (event.target.name === "json") {
    try {
      const spec = JSON.parse(canonicalSpecJson(JSON.parse(event.target.value)));
      state.specEditError = null;
      state.validation = { ok: true, message: "valid" };
      // Keep the editor and caret alive while typing; commit on blur.
      if (event.type === "change") {
        state.spec = spec;
        validateSpec();
        chooseDefaultSignal();
        chooseDefaultTarget();
        renderAll();
      }
    } catch (err) {
      state.specEditError = err.message || String(err);
      state.validation = { ok: false, message: err.message };
    }
    renderValidationBadge();
    renderSpecActions();
    return;
  }
  if (event.type === "input" && event.target.tagName === "TEXTAREA") return;
  const form = $("#specForm");
  try {
    const spec = specFromForm(form);
    state.spec = spec;
    state.specEditError = null;
    // Schema errors remain immediate; materializing the full dataset waits for
    // the committed change rather than running on every input keystroke.
    validateSpec({ materialize: event.type === "change" });
    chooseDefaultSignal();
    chooseDefaultTarget();
    form.elements.json.value = specEditorJson(spec);
    refreshSpecDrivenViews();
  } catch (err) {
    state.specEditError = err.message || String(err);
    state.validation = { ok: false, message: err.message || String(err) };
    renderValidationBadge();
    renderSpecActions();
  }
}

function handleSpecClick(event) {
  const add = event.target.closest("[data-add-source]");
  if (add) {
    event.preventDefault();
    const spec = structuredClone(state.spec || defaultSpec());
    spec.sources = [...(spec.sources || []), { id: nextSourceId(spec), role: "metadata", input: "" }];
    state.spec = spec;
    state.specEditError = null;
    validateSpec();
    renderAll();
    return;
  }
  const remove = event.target.closest("[data-remove-source]");
  if (remove) {
    event.preventDefault();
    const index = Number(remove.dataset.removeSource);
    const spec = structuredClone(state.spec || defaultSpec());
    spec.sources = (spec.sources || []).filter((_, i) => i !== index);
    state.spec = spec;
    state.specEditError = null;
    validateSpec();
    chooseDefaultTarget();
    renderAll();
  }
}

function refreshSpecDrivenViews() {
  renderSpecActions();
  renderKpis();
  renderDatasetMap();
  renderDatasetAlerts();
  renderFiles();
  renderTargetSelect();
  renderSignalSelect();
  renderVizTabs();
  renderValidationBadge();
  setStatus(datasetStatus());
  drawViz();
}
